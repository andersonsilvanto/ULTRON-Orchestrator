from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_inno_setup_installs_for_current_user_and_preserves_app_data() -> None:
    installer = (
        PROJECT_ROOT / "installer" / "ultron_setup.iss"
    ).read_text(encoding="utf-8")

    assert "DefaultDirName={autopf}\\ULTRON-Orchestrator" in installer
    assert "PrivilegesRequired=lowest" in installer
    assert "PrivilegesRequiredOverridesAllowed=dialog" in installer
    assert "Uninstallable=yes" in installer
    assert 'Name: "{autoprograms}\\ULTRON-Orchestrator"' in installer
    assert 'Tasks: desktopicon' in installer
    assert "Flags: checkedonce" in installer
    assert "Flags: postinstall nowait skipifsilent runasoriginaluser" in installer
    assert "[UninstallDelete]" not in installer


def test_build_script_compiles_installer_when_inno_setup_is_available() -> None:
    build_script = (
        PROJECT_ROOT / "scripts" / "build_exe.ps1"
    ).read_text(encoding="utf-8")

    assert "ISCC.exe" in build_script
    assert "Inno Setup 6" in build_script
    assert "installer\\ultron_setup.iss" in build_script
    assert "Setup-ULTRON-Orchestrator.exe" in build_script
    assert "& $isccPath $installerScript" in build_script
