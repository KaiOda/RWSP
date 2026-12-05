# OAI2 price check

On December 4, 2026, the public OpenAI Standard short-context USD pricing table showed the rates below per million text tokens. They agree with the [archived transport preflight](openai-direct-transport-preflight.md). Neither lookup establishes a project-specific invoice or model entitlement. Both model cards list Responses support and explicit reasoning effort `none`. [OpenAI Standard pricing](https://developers.openai.com/api/docs/pricing?latest-pricing=standard&latest-pricing-expanded=true) · [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna.md) · [GPT-5.6 Luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna.md)

| Model | Uncached input | Cached input | 30-minute write | 12-hour write | Output |
|---|---:|---:|---:|---:|---:|
| `gpt-6-luna` | $0.10 | $0.01 | $0.125 | $0.25 | $0.50 |
| `gpt-5.6-luna` | $0.20 | $0.02 | $0.25 | $0.50 | $1.20 |

## New exposure by design

Each row is a separate design. The reserve per model equals its create limit times (input cap × 30-minute write rate + output cap × output rate), divided by one million. The last column applies ordinary uncached input rates at the same token maxima. Calculations assume one synchronous Standard create per slot, no retries or replacement, no tools or regional premium, and explicit caching with zero breakpoints and no long-lived writes. Each input token incurs one applicable rate. Reasoning tokens count toward billed output. [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching.md) · [OpenAI token accounting](https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens)

| Creates per model | Input / output caps per create | GPT-6 Luna reserve | GPT-5.6 Luna reserve | Combined reserve | Combined uncached at caps |
|---:|---:|---:|---:|---:|---:|
| 96 | 4,096 / 2,048 | $0.1474560 | $0.3342336 | $0.4816896 | $0.4521984 |
| 112 | 4,096 / 2,048 | $0.1720320 | $0.3899392 | $0.5619712 | $0.5275648 |
| 96 | 512 / 128 | $0.0122880 | $0.0270336 | $0.0393216 | $0.0356352 |
| 112 | 512 / 128 | $0.0143360 | $0.0315392 | $0.0458752 | $0.0415744 |

The 512/128 ceiling requires an enforced pre-create guard. For each slot, bind an exact count of the full input to the same model and immutable request. Permit a create only when the count is a positive integer at most 512, the wire sets `max_output_tokens=128`, and the full slot reserve fits the remaining model and combined caps. A missing, mismatched or oversized count blocks the create. Apply the same rule with 4,096 and 2,048 for the larger envelope. The counting endpoint includes message framing and is free, but using it discloses the input to OpenAI. This price review used public documents only. Packet fit and actual spend remain unmeasured. [OpenAI token accounting](https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens)

## Interpreting invalid_prompt

The Responses reference lists `invalid_prompt` among generation error codes and provides a separate human-readable error message. It lists some policy-specific error codes separately. The code alone leaves the underlying reason, processing stage, model behavior and billing unresolved. Preserve the exact error and available request ID privately, quote only redacted fields in reports, and score a missing forecast according to the registered missing-data rule. When a provider message explicitly reports a safety block, record that wording and stop the affected trial. OpenAI documents a support channel for reporting possible mistakes with redacted context. [Responses error schema](https://developers.openai.com/api/reference/resources/responses/methods/create) · [OpenAI Help Center on safety checks and reporting](https://help.openai.com/en/articles/20001326-additional-safety-checks-for-biological-and-cybersecurity-requests-in-chatgpt-codex-and-the-api)
