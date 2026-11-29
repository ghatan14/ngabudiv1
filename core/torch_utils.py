"""Utilitas torch yang dipakai bersama student dan teacher.

`disable_fusion` awalnya hanya dipasang di student, dan kelalaian itu membuat
VLOD-TTA gagal DIAM-DIAM: `_setup()` memilih parameter BatchNorm, lalu
`predict()` pertama memfusikan Conv+BN menjadi Conv-berbias dan MENGGANTI
modulnya. Parameter yang dipegang optimizer TTA jadi yatim -- tidak lagi
terhubung ke graf komputasi -- sehingga adaptasi teacher tidak melakukan apa pun
sejak frame pertama, tanpa satu pun pesan error. Crash `load_state_dict` saat
reset hanyalah gejala yang kebetulan terlihat.

Aturan umumnya: model apa pun yang bobotnya berubah saat runtime tidak boleh
difusikan. Fusi mengasumsikan Conv dan BN keduanya beku.
"""

from __future__ import annotations

import contextlib
import types

import torch

# Nama atribut instans yang dipasang `disable_fusion`. Keduanya adalah METODE
# TERIKAT, dan itu berarti mereka TIDAK BISA DI-PICKLE (lihat catatan di
# `without_fusion_patch`).
_FUSION_PATCH_ATTRS = ("fuse", "is_fused")


def _noop_fuse(self, *a, **k):
    """Pengganti fuse() yang tidak melakukan apa pun. Fungsi tingkat modul --
    sengaja BUKAN lambda, supaya bisa dipickle."""
    return self


def _always_fused(self, *a, **k):
    return True


def disable_fusion(nn_model) -> None:
    """Jadikan fuse() no-op agar topologi Conv+BN tidak pernah berubah."""
    nn_model.fuse = types.MethodType(_noop_fuse, nn_model)
    nn_model.is_fused = types.MethodType(_always_fused, nn_model)


@contextlib.contextmanager
def without_fusion_patch(nn_model):
    """Lepas sementara patch fusi supaya model dapat DISIMPAN.

    =====================================================================
    KENAPA INI PERLU
    =====================================================================
    `disable_fusion` memasang metode terikat pada INSTANS. Saat `torch.save`
    memickle model, metode terikat diserialisasi lewat NAMA fungsinya, lalu
    saat dimuat pickle memanggil `getattr(model, nama_itu)`. Nama itu tidak
    pernah ada sebagai atribut, sehingga `nn.Module.__getattr__` melempar:

        AttributeError: 'DetectionModel' object has no attribute '<lambda>'

    Kegagalannya terjadi saat MEMUAT, bukan saat menyimpan, jadi berkasnya
    tampak berhasil ditulis dan baru rusak berjam-jam kemudian -- persis saat
    dipakai membandingkan model dasar dengan model teradaptasi.

    Solusinya bukan mengganti lambda dengan fungsi bernama: pickle tetap
    mencarinya lewat `getattr` pada instans. Patch-nya harus benar-benar
    DILEPAS sebelum menyimpan, lalu dipasang kembali sesudahnya.
    """
    saved = {k: nn_model.__dict__.pop(k)
             for k in _FUSION_PATCH_ATTRS if k in nn_model.__dict__}
    try:
        yield
    finally:
        nn_model.__dict__.update(saved)


@contextlib.contextmanager
def tolerant_unpickle():
    """Izinkan pemuatan checkpoint yang TERLANJUR menyimpan patch fusi.

    Berkas yang ditulis sebelum perbaikan di atas memuat rujukan ke `<lambda>`.
    Di dalam konteks ini, permintaan atribut semacam itu dijawab dengan no-op
    yang picklable alih-alih melempar AttributeError -- yang secara kebetulan
    justru perilaku yang memang diinginkan, karena fusi memang harus mati.

    Dengan begini checkpoint lama tetap dapat dipakai tanpa mengulang run
    adaptasi yang panjang.
    """
    import torch.nn as nn

    orig = nn.Module.__getattr__

    # `<lambda>` berasal dari berkas yang ditulis versi paling awal;
    # `_noop_fuse` / `_always_fused` dari versi antara yang sudah memakai
    # fungsi bernama tetapi belum melepas patch sebelum menyimpan.
    rescue = {"<lambda>", "_noop_fuse", "_always_fused"}

    def patched(self, name):
        if name in rescue or "<lambda>" in name:
            fn = _always_fused if name == "_always_fused" else _noop_fuse
            return types.MethodType(fn, self)
        return orig(self, name)

    nn.Module.__getattr__ = patched
    try:
        yield
    finally:
        nn.Module.__getattr__ = orig


def is_fused(nn_model) -> bool:
    """True bila modul sudah difusikan (ada Conv berbias tanpa BN pasangannya)."""
    import torch.nn as nn
    n_bn = sum(1 for m in nn_model.modules() if isinstance(m, nn.BatchNorm2d))
    return n_bn == 0


def count_norm_params(nn_model) -> int:
    import torch.nn as nn
    types_ = (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm, nn.InstanceNorm2d)
    return sum(1 for m in nn_model.modules() if isinstance(m, types_)
               for p in m.parameters(recurse=False) if p is not None)


@torch.no_grad()
def safe_copy_state(nn_model, state: dict) -> tuple[int, int]:
    """Salin tensor yang namanya dan bentuknya cocok saja.

    Return (jumlah_tersalin, jumlah_dilewati). Dipakai menggantikan
    `load_state_dict` di mana pun topologi kedua sisi mungkin berbeda.
    """
    own = nn_model.state_dict()
    copied = 0
    for k, v in own.items():
        src = state.get(k)
        if src is None or src.shape != v.shape:
            continue
        v.copy_(src.to(v.device))
        copied += 1
    return copied, len(own) - copied
