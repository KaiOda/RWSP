"""Durable shared spend guard and stateless REST request accounting."""

import json
import os
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPException
from time import perf_counter_ns

from .construction import Usage
from .neural import unique_fields
from .pilot import INPUT_MARGIN_TOKENS, OPENAI_SHORT_CONTEXT_LIMIT

SPEND_CAP = 25_000_000
CALIBRATION_CAP = 9_000_000
EXTENDED_CALIBRATION_CAP = 13_000_000
CALIBRATION_CAPS = (CALIBRATION_CAP, EXTENDED_CALIBRATION_CAP)


class SpendLedger:
    """Lock the journal for the operation and commit every reservation before sending."""

    def __init__(self, path, *, calibration_cap=CALIBRATION_CAP):
        if type(calibration_cap) is not int or calibration_cap not in CALIBRATION_CAPS:
            raise ValueError("unknown calibration budget allocation")
        self.path = path
        self.calibration_cap = calibration_cap

    def __enter__(self):
        self.stream = self.path.open("a+b", buffering=0)
        try:
            self.stream.seek(0)
            if os.name == "nt":
                from msvcrt import LK_NBLCK, locking
                locking(self.stream.fileno(), LK_NBLCK, 1)
            else:
                from fcntl import LOCK_EX, LOCK_NB, flock
                flock(self.stream.fileno(), LOCK_EX | LOCK_NB)
            self.rows = []
            self.closed = {}
            self.reserved = {}
            self.stopped = False
            for line in self.stream:
                if not line.endswith(b"\n"):
                    raise ValueError("spend journal contains an incomplete row")
                self._accept(json.loads(line, object_pairs_hook=unique_fields))
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, *_):
        self.stream.close()

    def _accept(self, row):
        event, sequence = row["event"], row["sequence"]
        if event == "reserved":
            if (type(row["reserved_microusd"]) is not int or row["reserved_microusd"] <= 0
                    or row["phase"] not in ("calibration", "release")
                    or sequence != len(self.reserved) + 1 or not self._admits(row)):
                raise ValueError("invalid spend reservation")
            self.reserved[sequence] = row
        elif event == "returned":
            billed, guarded = row["billed_microusd"], row["guarded_microusd"]
            if (sequence not in self.reserved or sequence in self.closed
                    or ((billed, guarded) != (None, None) and (
                        type(billed) is not int or type(guarded) is not int or not 0 <= billed <= guarded
                    ))):
                raise ValueError("invalid spend settlement")
            self.closed[sequence] = row
            self.stopped |= row.get("token_reservation_exceeded", False)
        elif event != "skipped":
            raise ValueError("unknown spend journal event")
        self.rows.append(row)

    def _append(self, row):
        line = json.dumps(row, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
        self._accept(row)
        try:
            if self.stream.write(line) != len(line):
                raise OSError("could not write complete spend journal row")
            os.fsync(self.stream.fileno())
        except OSError:
            self.stopped = True
            raise

    def summary(self, *, through_run=None):
        reserved, closed = self.reserved, self.closed
        stopped = self.stopped
        if through_run is not None:
            index = next((index for index in range(len(self.rows) - 1, -1, -1)
                          if self.rows[index].get("run") == through_run), None)
            if index is None:
                raise ValueError("run is absent from the shared spend journal")
            prefix = self.rows[:index + 1]
            reserved = {row["sequence"]: row for row in prefix if row["event"] == "reserved"}
            closed = {row["sequence"]: row for row in prefix if row["event"] == "returned"}
            stopped = any(row.get("token_reservation_exceeded", False) for row in closed.values())
        known = unknown = guarded = calibration = 0
        for sequence, reservation in reserved.items():
            returned = closed.get(sequence, {})
            accounted = returned.get("guarded_microusd")
            if accounted is None:
                accounted = reservation["reserved_microusd"]
                unknown += accounted
            else:
                known += returned["billed_microusd"]
            guarded += accounted
            if reservation["phase"] == "calibration":
                calibration += accounted
        return {
            "estimated_microusd": known, "unknown_reserved_microusd": unknown,
            "guarded_microusd": guarded, "calibration_guarded_microusd": calibration,
            "spend_cap_microusd": SPEND_CAP, "calibration_cap_microusd": self.calibration_cap,
            "request_count": len(reserved), "stopped": stopped,
        }

    def _admits(self, record):
        state = self.summary()
        amount = record["reserved_microusd"]
        limit = record.get("calibration_cap_microusd", CALIBRATION_CAP)
        return (type(limit) is int and limit in CALIBRATION_CAPS and not self.stopped
                and state["guarded_microusd"] + amount <= SPEND_CAP
                and (record["phase"] != "calibration"
                     or state["calibration_guarded_microusd"] + amount <= limit))

    def reserve(self, record):
        """Return a reservation ID, or None when either applicable cap would be exceeded."""
        if record.get("calibration_cap_microusd", CALIBRATION_CAP) != self.calibration_cap:
            raise ValueError("request does not use the active calibration budget allocation")
        if not self._admits(record):
            return None
        sequence = len(self.reserved) + 1
        self._append({**record, "event": "reserved", "sequence": sequence})
        return sequence

    def skip(self, record, failure):
        self._append({**record, "event": "skipped", "sequence": None, "failure": failure})

    def close_request(self, sequence, record, *, billed_microusd, guarded_microusd):
        self._append({
            **record, "event": "returned", "sequence": sequence,
            "billed_microusd": billed_microusd, "guarded_microusd": guarded_microusd,
        })


class GuardedRequests:
    def __init__(self, ledger, send, *, run_id, phase="calibration", notify=print):
        self.ledger = ledger
        self.send = send
        self.run_id = run_id
        self.phase = phase
        self.notify = notify
        self.unavailable = {}

    def request(self, model, label, mode, context, *, output_bound):
        timestamp = datetime.now(UTC).isoformat()
        openai = model.provider == "openai"
        rates = (2, 10) if model.model == "gemini-4-carbon" and timestamp[:10] < "2026-12-01" else model.rates
        prompt = json.dumps(context, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        input_bound = len(prompt.encode("utf-8")) + INPUT_MARGIN_TOKENS
        reserve = input_bound * model.rates[0] + output_bound * model.rates[1]
        record = {
            "run": self.run_id, "phase": self.phase, "provider": model.provider, "model": model.model,
            "label": label, "mode": mode, "started_utc": timestamp,
            "input_token_bound": input_bound, "output_token_bound": output_bound,
            "reserved_microusd": reserve, "rates_usd_per_million": rates,
            "guard_rates_usd_per_million": model.rates,
            "request_input_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        }
        if self.ledger.calibration_cap != CALIBRATION_CAP:
            record["calibration_cap_microusd"] = self.ledger.calibration_cap
        failure = self.unavailable.get(model.model)
        sequence = None
        if failure is None and not (openai and input_bound > OPENAI_SHORT_CONTEXT_LIMIT):
            sequence = self.ledger.reserve(record)
        if sequence is None:
            failure = failure or "budget_preflight"
            self.ledger.skip(record, failure)
            self.notify(f"{label}: {failure}")
            return None, Usage(), failure

        request = {"model": model.model, "input": prompt, "store": False}
        if openai:
            request.update(max_output_tokens=output_bound, reasoning={"effort": model.reasoning},
                           service_tier="default", prompt_cache_options={"mode": "explicit"})
        else:
            request["generation_config"] = {"max_output_tokens": output_bound, "thinking_level": model.reasoning}

        self.notify(f"{label}: request {sequence} started")
        started = perf_counter_ns()
        try:
            status, response = self.send(model.provider, request)
        except (OSError, HTTPException, ValueError):
            status, response = None, {}
            failure = "provider_transport"
        if type(response) is not dict:
            response = {}
        provider_status = response.get("status")
        if status not in (None, 200):
            failure = f"provider_http_{status}"
            if status in (401, 402, 403, 404, 429):
                self.unavailable[model.model] = f"provider_unavailable_after_http_{status}"
        elif status == 200 and provider_status not in ("completed", "incomplete"):
            failure = "provider_response"

        billed, guarded = None, None
        exceeded = False
        usage = Usage()
        tokens = response.get("usage")
        if type(tokens) is dict:
            incoming = tokens.get("input_tokens" if openai else "total_input_tokens")
            outgoing = tokens.get("output_tokens" if openai else "total_output_tokens")
            thinking = 0 if openai else tokens.get("total_thought_tokens", 0)
            if all(type(count) is int and count >= 0 for count in (incoming, outgoing, thinking)):
                outgoing += thinking
                billed = incoming * rates[0] + outgoing * rates[1]
                guarded = incoming * model.rates[0] + outgoing * model.rates[1]
                exceeded = incoming > input_bound or outgoing > output_bound
                usage = Usage(incoming, outgoing, billed / 1_000_000)

        raw = None
        steps_key, message_type, text_type = (
            ("output", "message", "output_text") if openai else ("steps", "model_output", "text")
        )
        if failure is None and type(response.get(steps_key)) is list:
            raw = "".join(
                content["text"] for step in response[steps_key]
                if type(step) is dict and step.get("type") == message_type and type(step.get("content")) is list
                for content in step["content"]
                if type(content) is dict and content.get("type") == text_type and type(content.get("text")) is str
            )
        self.ledger.close_request(
            sequence, {
                **record, "http_status": status, "provider_status": provider_status,
                "returned_model": response.get("model"), "failure": failure, "output": raw,
                "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                "elapsed_ns": perf_counter_ns() - started, "token_reservation_exceeded": exceeded,
                "incomplete_details": response.get("incomplete_details"),
            }, billed_microusd=billed, guarded_microusd=guarded,
        )
        self.notify(f"{label}: {failure or provider_status}")
        return raw, usage, failure
