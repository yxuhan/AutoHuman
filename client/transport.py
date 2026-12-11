"""SSH control and atomic, checksummed streaming transfers; no server callback."""
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import time
import uuid

from common import sha


class SSH:
    def __init__(self, config):
        self.config = config
        command = config["ssh"]
        if isinstance(command, str):
            command = shlex.split(command, posix=True)
        if not command or Path(command[0]).stem.lower() not in ("ssh", "ssh.exe"):
            raise ValueError("remote.ssh must be an SSH argv array or command")
        self.argv = [command[0], "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                     "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                     "-o", "ClearAllForwardings=yes", *command[1:]]
        self.root = PurePosixPath(config["repo"])
        if not self.root.is_absolute():
            raise ValueError("remote.repo must be an absolute Linux path")

        self.python = config.get('python')
        self.runtime_env = {}
        if not self.python:
            runtime = json.loads(self.run(['sh', self.root / 'tools/conda-python.sh',
                                           config.get('conda_env', 'autohuman-geo')]))
            self.python, self.runtime_env = runtime['python'], runtime['env']

    def command(self, argv):
        if self.runtime_env and str(argv[0]) == self.python:
            argv = ['env', *(f'{k}={v}' for k, v in self.runtime_env.items()), *argv]
        return self.argv + [shlex.join([str(x) for x in argv])]

    def run(self, argv, timeout=90, retries=8):
        error = None
        for attempt in range(retries):
            try:
                result = subprocess.run(self.command(argv), capture_output=True, timeout=timeout)
                if result.returncode != 0:
                    message = result.stderr.decode("utf-8", "replace").strip()
                    # Application errors are not transient SSH transport failures.
                    if result.returncode != 255:
                        raise RuntimeError(message or result.stdout.decode("utf-8", "replace"))
                    raise ConnectionError(message)
                return result.stdout.decode("utf-8")
            except (ConnectionError, subprocess.TimeoutExpired) as exc:
                error = exc
                if attempt + 1 < retries:
                    print(f"SSH temporarily unavailable; retry {attempt + 2}/{retries}...", flush=True)
                    time.sleep(min(2 ** attempt, 15))
        raise ConnectionError(f"SSH failed after {retries} attempts: {error}")

    def run_with_env(self, argv, environment, timeout=90):
        """Pass credentials through encrypted SSH stdin, never command arguments."""
        source = (
            "import json,os,subprocess,sys;v=json.load(sys.stdin);"
            "e=os.environ.copy();e.update(v['env']);"
            "p=subprocess.run(v['argv'],env=e,stdin=subprocess.DEVNULL);sys.exit(p.returncode)"
        )
        payload = json.dumps({'argv': list(map(str, argv)), 'env': environment}).encode()
        result = subprocess.run(self.command([self.python, '-c', source]), input=payload,
                                capture_output=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError('Remote authenticated command failed; check server task logs')
        return result.stdout.decode('utf-8')

    def code(self, source):
        return json.loads(self.run([self.python, "-c", source]))

    def upload(self, local, remote, immutable=False):
        local, remote = Path(local), str(remote)
        digest = sha(local)
        source = (
            "import sys,os,hashlib,json,uuid;from pathlib import Path;"
            f"p=Path({remote!r});expected={digest!r};p.parent.mkdir(parents=True,exist_ok=True);"
            "t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.upload');h=hashlib.sha256();"
            "f=t.open('wb');\n"
            "try:\n"
            + (" if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise ValueError('Immutable remote input already exists with different content')\n" if immutable else "") +
            " for block in iter(lambda:sys.stdin.buffer.read(1048576),b''):f.write(block);h.update(block)\n"
            " f.close()\n"
            " if h.hexdigest()!=expected:raise ValueError('Upload hash mismatch')\n"
            " os.replace(t,p)\n"
            " print(json.dumps({'sha256':h.hexdigest(),'path':str(p)}))\n"
            "finally:\n f.close();t.unlink(missing_ok=True)\n"
        )
        for attempt in range(8):
            try:
                with local.open("rb") as stream:
                    result = subprocess.run(self.command([self.python, "-c", source]), stdin=stream,
                                            capture_output=True, timeout=1800)
                if result.returncode:
                    if result.returncode != 255:
                        raise RuntimeError(result.stderr.decode("utf-8", "replace"))
                    raise ConnectionError(result.stderr.decode("utf-8", "replace"))
                response = json.loads(result.stdout)
                if response["sha256"] != digest:
                    raise ValueError("Upload acknowledgement hash mismatch")
                return response
            except (ConnectionError, subprocess.TimeoutExpired):
                if attempt == 7:
                    raise
                print(f"Upload interrupted; retry {attempt + 2}/8...", flush=True)
                time.sleep(min(2 ** attempt, 15))

    def download(self, artifact, local):
        local = Path(local)
        if local.exists() and sha(local) == artifact["sha256"]:
            return local
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(local.name + "." + uuid.uuid4().hex + ".download")
        source = f"import sys,shutil;f=open({artifact['path']!r},'rb');shutil.copyfileobj(f,sys.stdout.buffer)"
        try:
            for attempt in range(8):
                try:
                    with temporary.open("wb") as stream:
                        result = subprocess.run(self.command([self.python, "-c", source]), stdout=stream,
                                                stderr=subprocess.PIPE, timeout=1800)
                    if result.returncode:
                        raise ConnectionError(result.stderr.decode("utf-8", "replace"))
                    if sha(temporary) != artifact["sha256"]:
                        raise ValueError("Download hash mismatch: " + artifact["path"])
                    os.replace(temporary, local)
                    return local
                except (ConnectionError, subprocess.TimeoutExpired):
                    if attempt == 7:
                        raise
                    print(f"Download interrupted; retry {attempt + 2}/8...", flush=True)
                    time.sleep(min(2 ** attempt, 15))
        finally:
            temporary.unlink(missing_ok=True)
