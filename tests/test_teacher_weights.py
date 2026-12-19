import pytest

from vanthex_algorithm.training.teacher_weights import download_and_audit_teacher


def test_teacher_audit_requires_immutable_revision(tmp_path):
    with pytest.raises(ValueError, match="40-character"):
        download_and_audit_teacher(tmp_path, revision="main")
