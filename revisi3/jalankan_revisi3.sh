#!/usr/bin/env bash
# =============================================================================
# Revisi 3 (Reviewer 3) -- antrean run GPU + rangkuman angka naskah (server Linux).
#
# Jalankan dari AKAR repo ngabudi, di environment yang biasa dipakai:
#     bash revisi3/jalankan_revisi3.sh             # E4 + lintas-kondisi + rangkuman
#     bash revisi3/jalankan_revisi3.sh --seed34    # + NGABUDI seed 3 dan 4
#
# Agar tetap berjalan setelah SSH terputus:
#     mkdir -p runs/revisi3
#     nohup bash revisi3/jalankan_revisi3.sh --seed34 > runs/revisi3/log_semua.txt 2>&1 &
#     tail -f runs/revisi3/log_semua.txt
#
# Opsi lain: --lewati-promosi  --lewati-silang
# Interpreter lain: PYTHON=/path/ke/python bash revisi3/jalankan_revisi3.sh
#
# Semua langkah memakai harness yang SUDAH ADA (pembanding.driver,
# pembanding.ngabudi_seed, tools.perbandingan_shift). Tidak ada file lama yang
# diubah. Run yang JSON-nya sudah ada dilewati (resume), jadi aman diulang.
# =============================================================================
set -u
PY="${PYTHON:-python}"
W="runs/base/yolo26s_kitti.pt"
S="data/kitti/training/image_2"
E="data/kitti"
SEED34=0; PROMOSI=1; SILANG=1
for arg in "$@"; do
  case "$arg" in
    --seed34) SEED34=1 ;;
    --lewati-promosi) PROMOSI=0 ;;
    --lewati-silang) SILANG=0 ;;
    *) echo "opsi tidak dikenal: $arg"; exit 2 ;;
  esac
done
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUTF8=1
mkdir -p runs/revisi3
for f in "$W" "$S" "$E"; do
  [ -e "$f" ] || { echo "[BERHENTI] tidak ditemukan: $f (jalankan dari akar repo)"; exit 1; }
done
echo "[revisi3] python: $("$PY" -c 'import sys; print(sys.executable)')  git: $(git rev-parse --short HEAD 2>/dev/null || echo '-')"

echo; echo "== 0. Tabel pembanding yang sudah ada (tanpa run baru) =="
"$PY" -m pembanding.tabel --out-dir runs/pembanding

if [ "$PROMOSI" = 1 ]; then
  echo; echo "== 1. E4: promosi student-only ON, seed 0,1,2 (~40 menit/seed) =="
  "$PY" -m pembanding.driver --weights "$W" --stream "$S" --eval-root "$E" --shift 0.4 \
      --metode beku --seeds 0,1,2 --ngabudi \
      "--ngabudi-extra=--trigger-frames 20 --checkpoints 12 --eval-restored --student-positive" \
      --out-dir runs/revisi3/promo 2>&1 | tee runs/revisi3/log_promo.txt
fi

if [ "$SEED34" = 1 ]; then
  echo; echo "== 2. NGABUDI (promosi OFF, konfigurasi utama) seed 3 dan 4 =="
  "$PY" -m pembanding.driver --weights "$W" --stream "$S" --eval-root "$E" --shift 0.4 \
      --metode beku --seeds 3,4 --ngabudi \
      --out-dir runs/pembanding 2>&1 | tee runs/revisi3/log_seed34.txt
fi

if [ "$SILANG" = 1 ]; then
  echo; echo "== 3. Lintas-kondisi (pengganti Tabel 8) untuk tiap checkpoint NGABUDI =="
  for s in 0 1 2 3 4; do
    ck="runs/pembanding/ngabudi_s${s}_adapted.pt"
    out="runs/revisi3/silang_s${s}"
    if [ -f "$ck" ] && [ ! -f "${out}.json" ]; then
      "$PY" -m tools.perbandingan_shift --base "$W" --adapted "$ck" --eval-root "$E" \
          --shift 0.4 --max-eval 400 --out "$out" 2>&1 | tee "runs/revisi3/log_silang_s${s}.txt"
    fi
  done
fi

echo; echo "== 4. Rangkum semua angka naskah dari keluaran run =="
"$PY" -m revisi3.rangkum 2>&1 | tee runs/revisi3/log_rangkum.txt
echo
echo "Selesai. Hasil: runs/revisi3/TABEL_REVISI3.md (+ .json), salinannya di revisi3/hasil/."
echo "Kirim ke Claude:  git add revisi3/hasil && git commit -m 'Revisi 3: hasil rangkuman' && git push"
