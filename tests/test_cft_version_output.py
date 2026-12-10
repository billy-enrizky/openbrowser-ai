from pathlib import Path
from unittest.mock import patch

from openbrowser.browser import chrome_args


def test_chrome_for_testing_version_output_is_parsed(tmp_path):
    launcher = tmp_path / "chrome"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    completed = type("Completed", (), {"stdout": "Google Chrome for Testing 159.0.8154.6 \n", "stderr": ""})
    with patch("subprocess.run", return_value=completed):
        version = chrome_args.chrome_version_from_executable(str(launcher))
    assert version == "159.0.8154.6"
    assert chrome_args.stealth_user_agent(str(launcher)) is not None
