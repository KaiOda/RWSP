"""Public importer and independent display gates. Uses only sealed public release bytes."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import direct_learning as dl


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=dl.ROOT/"evidence/dl-threshold-oai1/reviewed.json"
        cls.bundle=json.loads(cls.source.read_bytes())

    def test_wrong_digest_rejected_before_write(self):
        with TemporaryDirectory() as directory:
            target=Path(directory)/"out.json"
            with self.assertRaises(ValueError):
                dl.ingest(self.source,"0"*64,target)
            self.assertFalse(target.exists())

    def test_synthetic_disposition_is_not_publishable(self):
        with self.assertRaises(ValueError):
            dl.public_view(self.bundle|{"kind":"synthetic"})

    def test_inconsistent_pair_coverage_is_not_publishable(self):
        value=copy.deepcopy(self.bundle)
        value["science"]["pairs"][0]["eligible"]=not value["science"]["pairs"][0]["eligible"]
        with self.assertRaises(ValueError):
            dl.public_view(value)

    def test_reimport_matches_public_data(self):
        with TemporaryDirectory() as directory:
            target=Path(directory)/"out.json"
            dl.ingest(self.source,hashlib.sha256(self.source.read_bytes()).hexdigest(),target)
            self.assertEqual(target.read_bytes(),(dl.ROOT/"data/direct-learning.json").read_bytes())


if __name__=="__main__":
    unittest.main()

