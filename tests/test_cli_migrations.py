"""Tests for the ``db`` CLI command group."""

from __future__ import annotations

import argparse

from abstracts_explorer.cli import migrations as migrations_cli
from abstracts_explorer.db import current_revision, head_revision


def _args(**overrides):
    base = {
        "revision": None,
        "yes": False,
        "dry_run": False,
        "json": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


class TestDbStatus:
    def test_unversioned_database_returns_one(self, db_manager, capsys):
        assert migrations_cli.db_status_command(_args()) == 1
        output = capsys.readouterr().out
        assert "not at the head revision" in output
        assert "Versioned: no" in output

    def test_json_output(self, db_manager, capsys):
        assert migrations_cli.db_status_command(_args(json=True)) == 1
        output = capsys.readouterr().out
        assert '"versioned": false' in output


class TestDbMigrate:
    def test_migrate_fresh_database(self, db_manager, capsys):
        assert migrations_cli.db_migrate_command(_args()) == 0
        output = capsys.readouterr().out
        assert "up to date" in output

        from abstracts_explorer.db import DatabaseManager

        with DatabaseManager() as db:
            db.connect()
            assert current_revision(db.engine) == head_revision()

    def test_migrate_dry_run_does_not_write(self, db_manager, capsys):
        assert migrations_cli.db_migrate_command(_args(dry_run=True)) == 0
        output = capsys.readouterr().out
        assert "dry run" in output

        from abstracts_explorer.db import DatabaseManager

        with DatabaseManager() as db:
            db.connect()
            assert current_revision(db.engine) is None


class TestDbStamp:
    def test_stamp_requires_revision(self, db_manager, capsys):
        assert migrations_cli.db_stamp_command(_args()) == 1
        assert "revision is required" in capsys.readouterr().err

    def test_stamp_head(self, db_manager, capsys):
        migrations_cli.db_migrate_command(_args())
        head = head_revision()
        assert head is not None

        assert migrations_cli.db_stamp_command(_args(revision=head)) == 0
        assert "Stamped" in capsys.readouterr().out


class TestDbDowngrade:
    def test_downgrade_requires_revision(self, db_manager, capsys):
        assert migrations_cli.db_downgrade_command(_args()) == 1
        assert "revision is required" in capsys.readouterr().err

    def test_downgrade_aborts_without_confirmation(self, db_manager, monkeypatch, capsys):
        migrations_cli.db_migrate_command(_args())
        monkeypatch.setattr(migrations_cli, "_confirm", lambda *a, **k: False)

        assert migrations_cli.db_downgrade_command(_args(revision="base")) == 1
        assert "Aborted" in capsys.readouterr().out

    def test_downgrade_to_base(self, db_manager, capsys):
        migrations_cli.db_migrate_command(_args())

        assert migrations_cli.db_downgrade_command(_args(revision="base", yes=True)) == 0
        output = capsys.readouterr().out
        assert "Downgraded" in output
        assert "Versioned: yes" in output
