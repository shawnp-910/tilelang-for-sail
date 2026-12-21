import pytest

from tilelang.engine import callback


@pytest.mark.parametrize("legacy", [False, True])
def test_ppu_postproc_callback(monkeypatch, legacy):
    calls = []

    def record(name, f, override):
        calls.append((name, f, override))

    monkeypatch.setattr(callback.tvm_ffi, "register_global_func", record)
    register = callback.register_hggc_postproc if legacy else callback.register_ppu_postproc
    decorate = callback.register_hggc_postproc_callback if legacy else callback.register_ppu_postproc_callback

    def postproc(code, target):
        return code

    register(postproc, override=False)
    assert decorate(postproc) is postproc
    assert decorate()(postproc) is postproc
    assert decorate(override=False)(postproc) is postproc
    assert decorate(False)(postproc) is postproc
    assert calls == [("tilelang_callback_ppu_postproc", postproc, flag) for flag in (False, True, True, False, False)]
    with pytest.raises(TypeError):
        decorate("invalid")
