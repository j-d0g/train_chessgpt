"""run_docker.sh must only reference files that actually exist (T-03).

The helper script invokes ``python <script>`` and ``python train.py
<config>`` inside the container, where the repo is copied to /app. If a
referenced config or script path is wrong, the subcommand fails at runtime
with a confusing ``can't open file`` error. These tests pin every such path
against the repo so a dead reference is caught immediately.
"""
import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DOCKER = os.path.join(REPO_ROOT, "run_docker.sh")


def _script_text():
    with open(RUN_DOCKER) as f:
        return f.read()


def test_run_docker_exists():
    assert os.path.exists(RUN_DOCKER)


def test_referenced_config_files_exist():
    """Every ``train.py config/<file>`` reference resolves to a real file."""
    text = _script_text()
    configs = re.findall(r"train\.py\s+(config/\S+\.py)", text)
    assert configs, "expected at least one config/*.py reference in run_docker.sh"
    for cfg in configs:
        path = os.path.join(REPO_ROOT, cfg)
        assert os.path.exists(path), f"run_docker.sh references missing config: {cfg}"


def test_referenced_python_scripts_exist():
    """Every ``chessgpt python <script>.py`` reference resolves to a real file.

    Excludes the ``config/`` configs (covered above) and ``train.py`` /
    ``sample.py`` which live at the repo root.
    """
    text = _script_text()
    # capture the script path right after `chessgpt python `
    scripts = re.findall(r"chessgpt\s+python\s+(\S+\.py)", text)
    assert scripts, "expected python script invocations in run_docker.sh"
    for script in scripts:
        if script.startswith("config/"):
            continue  # configs are validated separately
        path = os.path.join(REPO_ROOT, script)
        assert os.path.exists(path), (
            f"run_docker.sh references missing script: {script}"
        )
