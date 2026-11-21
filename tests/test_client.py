"""Integrity boundaries that must work without UE, a GPU, or an SSH server."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client"))
from common import lock, sha, within
from transport import SSH


class LocalTransport(SSH):
    def __init__(self):
        super().__init__({"ssh": ["ssh", "unused"], "python": sys.executable, "repo": "/unused"})

    def command(self, argv):
        return [str(x) for x in argv]


class TransferTests(unittest.TestCase):
    def test_binary_round_trip_with_spaces_and_quotes(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            original = folder / "source ' café.bin"
            original.write_bytes(bytes(range(256)) * 8192)
            ssh = LocalTransport()
            item = ssh.upload(original, folder / "server ' file.bin")
            restored = ssh.download(item, folder / "download.bin")
            self.assertEqual(sha(original), sha(restored))

    def test_immutable_input_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_bytes(b"first input")
            ssh = LocalTransport()
            ssh.upload(a, b, immutable=True)
            a.write_bytes(b"different video")
            with self.assertRaisesRegex(RuntimeError, "Immutable"):
                ssh.upload(a, b, immutable=True)
            self.assertEqual(b.read_bytes(), b"first input")

    def test_bad_download_never_replaces_existing_file(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_bytes(b"corrupted remote result")
            b.write_bytes(b"previous valid result")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                LocalTransport().download({"path": str(a), "sha256": "0" * 64}, b)
            self.assertEqual(b.read_bytes(), b"previous valid result")
            self.assertEqual(list(Path(d).glob("*.download")), [])

    def test_scratch_paths_cannot_escape(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                within(Path(d) / "../outside", d)
            with self.assertRaises(ValueError):
                within(d, d)

    def test_concurrent_client_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with lock(Path(d) / "job.lock"):
                with self.assertRaises(RuntimeError):
                    with lock(Path(d) / "job.lock"):
                        pass


class PublishTests(unittest.TestCase):
    def test_external_edits_rejected_and_owned_retry_allowed(self):
        spec = importlib.util.spec_from_file_location("identity_io_test", ROOT / "metahuman_identity/pipeline_io.py")
        io = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(io)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            io.WORKER_CONTENT = root / "worker"
            io.WORKER_CONTENT.mkdir()
            source = io.WORKER_CONTENT / "MH.uasset"
            source.write_bytes(b"new character")
            project = root / "target/Test.uproject"
            target = project.parent / "Content/MH.uasset"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"user character")
            output = root / "receipt"
            output.mkdir()
            manifest = {"files": {"MH.uasset": sha(source)}}
            with self.assertRaisesRegex(RuntimeError, "external edits"):
                io.publish(project, manifest, output)
            self.assertEqual(target.read_bytes(), b"user character")
            target.unlink()
            io.publish(project, manifest, output)
            source.write_bytes(b"same task final diffuse")
            io.publish(project, {"files": {"MH.uasset": sha(source)}}, output)
            self.assertEqual(target.read_bytes(), source.read_bytes())


if __name__ == "__main__":
    unittest.main()
