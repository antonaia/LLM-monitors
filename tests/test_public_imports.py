def test_public_package_imports_without_router():
    import llm_monitors
    from llm_monitors.mirror import generate_mirror_variants, run_mirror_consistency

    assert llm_monitors.__version__
    assert callable(generate_mirror_variants)
    assert callable(run_mirror_consistency)


def test_public_monitor_registry_excludes_external_unavailable_monitors():
    from llm_monitors.monitors import MONITOR_PRESETS, MONITORS_REGISTRY

    assert "cross_model" not in MONITORS_REGISTRY
    assert "sae_features" not in MONITORS_REGISTRY
    assert "full_public" in MONITOR_PRESETS
    assert "cross_model" not in MONITOR_PRESETS["full_public"]
    assert "sae_features" not in MONITOR_PRESETS["full_public"]


def test_orchestrator_public_aliases_do_not_reference_removed_presets():
    from llm_monitors.orchestrator import Orchestrator

    class DummyModel:
        def parameters(self):
            return iter(())

    orchestrator = Orchestrator(DummyModel(), object(), monitors="all")

    assert orchestrator.monitors
