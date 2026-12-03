"""Exercise headless password delivery using synthetic credentials only."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/compute"))
import src.compute.ssh_cluster as cluster

TEST_OUTPUT = ROOT / "runs/infrastructure/rtai/validation"
HELPER = Path(cluster.__file__).with_name("ssh_askpass.sh")


class SSHAuthTests(unittest.TestCase):
    def setUp(self):
        TEST_OUTPUT.mkdir(parents=True, exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(dir=TEST_OUTPUT)
        self.addCleanup(self.folder.cleanup)
        self.password_file = Path(self.folder.name) / "test password.pass"

    def call_helper(self, env, prompt="test-user@example's password: "):
        return subprocess.run([str(HELPER), prompt], env=env,
                              stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, start_new_session=True, timeout=5)

    def test_file_password_is_literal_and_independent_of_controlling_terminal(self):
        secret = "  synthetic $value `literal` \\tail 密码  "
        for suffix in ("", "\nignored-second-line\n"):
            with self.subTest(suffix=suffix):
                self.password_file.write_text(secret + suffix)
                cfg = {"auth": {"password_file": str(self.password_file)}}
                with patch.dict(os.environ, {"SSH_ASKPASS_REQUIRE": "never",
                                             "SSH_ASKPASS": "/missing/helper",
                                             "SSHPASS": "unrelated"}, clear=True):
                    env = cluster.ssh_environment(cfg)
                    self.assertEqual(os.environ["SSH_ASKPASS_REQUIRE"], "never")
                    self.assertNotIn("CLUSTER_SSH_PASSWORD_FILE", os.environ)
                self.assertEqual(env["SSH_ASKPASS_REQUIRE"], "force")
                self.assertNotIn("SSHPASS", env)
                self.assertEqual(cluster.build_ssh_base_cmd("alias", **cfg["auth"])[0], "ssh")
                result = self.call_helper(env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, secret + "\n")
                self.assertEqual(result.stderr, "")

    def test_environment_password_does_not_inherit_a_different_password_file(self):
        with patch.dict(os.environ, {"CLUSTER_TEST_PASS": "synthetic $literal",
                                     "CLUSTER_SSH_PASSWORD_FILE": "/missing/stale.pass"}, clear=True):
            env = cluster.ssh_environment({"auth": {"password_env_var": "CLUSTER_TEST_PASS"}})
            self.assertNotIn("CLUSTER_SSH_PASSWORD_FILE", env)
            self.assertNotIn("SSHPASS", os.environ)
            result = self.call_helper(env, "Password:")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "synthetic $literal\n")

    def test_helper_does_not_answer_host_key_or_private_key_prompts(self):
        self.password_file.write_text("synthetic-never-disclose\n")
        env = cluster.ssh_environment({"auth": {"password_file": str(self.password_file)}})
        for prompt in ("Are you sure you want to continue connecting (yes/no)?",
                       "Enter passphrase for key '/example/key':"):
            with self.subTest(prompt=prompt):
                result = self.call_helper(env, prompt)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
        result = self.call_helper({**env, "SSH_ASKPASS_PROMPT": "confirm"}, "Password:")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")

    def test_key_auth_keeps_user_environment_and_does_not_install_helper(self):
        with patch.dict(os.environ, {"SSH_ASKPASS": "/user/helper",
                                     "SSH_ASKPASS_REQUIRE": "prefer"}, clear=True):
            self.assertEqual(cluster.ssh_environment({}), dict(os.environ))
        self.assertIn("BatchMode=yes", cluster.build_ssh_base_cmd("key-only"))


if __name__ == "__main__":
    unittest.main()
