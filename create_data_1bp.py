import os
import sys
import time
import numpy as np
import pandas as pd
import pyfaidx
import pyBigWig

# ---> UPDATE THESE PATHS TO MATCH YOUR MACHINE <---
CSV_PATH     = "/home/ada_h/hic_mesc_project/data/ipf_new_atac_loops_ward3.csv"
GENOME_FASTA = "/home/ada_h/mESC/reference_genome_mouse/Mus_musculus.GRCm38.dna.primary_assembly.fa"
ATAC_BW      = "/home/ada_h/hic_mesc_project/data/ATAC_Seq_Merged_NT_minusATP_rpgc.bw"
OUT_NPZ      = "/home/ada_h/hic_mesc_project/1bp_dna_50bp_atac_10kb_anchors_new_3clusters.npz"

SEQ_LEN = 10000  # 1 bp resolution for DNA -> (4, 10000)
N_BINS  = 200    # 50 bp resolution for ATAC -> (1, 200)


def resolve_chrom(chrom: str, valid_keys) -> str:
    """Matches UCSC ('chr1', 'chrM') or Ensembl ('1', 'MT') chromosome naming automatically."""
    if chrom in valid_keys:
        return chrom
    alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
    if alt in valid_keys:
        return alt
    if chrom in ("chrM", "M") and "MT" in valid_keys:
        return "MT"
    if chrom == "MT" and "chrM" in valid_keys:
        return "chrM"
    raise KeyError(f"Chromosome '{chrom}' not found in keys: {list(valid_keys)[:10]}")


def main():
    t0 = time.time()
    print(f"[1/4] Reading loop table from: {CSV_PATH}", flush=True)
    df = pd.read_csv(CSV_PATH)

    left_df = df[["Left_Chr", "Left_Start", "Left_End"]].rename(
        columns={"Left_Chr": "chr", "Left_Start": "start", "Left_End": "end"}
    )
    right_df = df[["Right_Chr", "Right_Start", "Right_End"]].rename(
        columns={"Right_Chr": "chr", "Right_Start": "start", "Right_End": "end"}
    )
    anchors = pd.concat([left_df, right_df], ignore_index=True).drop_duplicates().reset_index(drop=True)
    anchors["anchor_key"] = (
        anchors["chr"].astype(str) + ":" +
        anchors["start"].astype(str) + "-" +
        anchors["end"].astype(str)
    )
    total_anchors = len(anchors)
    chrom_groups = list(anchors.groupby("chr", sort=False))
    print(f"[2/4] Found {total_anchors:,} unique anchors across {len(chrom_groups)} chromosomes.", flush=True)

    genome = pyfaidx.Fasta(GENOME_FASTA, as_raw=True, sequence_always_upper=True)
    bw = pyBigWig.open(ATAC_BW)
    fasta_keys = set(genome.keys())
    bw_keys = set(bw.chroms().keys())

    # uint8 keeps 1-hot DNA 4x smaller on disk & RAM; cast to float32 inside Dataset
    base_map = np.zeros((128, 4), dtype=np.uint8)
    base_map[ord("A")] = [1, 0, 0, 0]
    base_map[ord("C")] = [0, 1, 0, 0]
    base_map[ord("G")] = [0, 0, 1, 0]
    base_map[ord("T")] = [0, 0, 0, 1]

    all_keys = []
    all_dna = []
    all_atac = []
    processed = 0

    print(f"[3/4] Extracting 1bp DNA (4, {SEQ_LEN}) + 50bp ATAC (1, {N_BINS}) tracks:", flush=True)
    for chrom_idx, (chrom, group) in enumerate(chrom_groups, start=1):
        c_start = time.time()
        fa_chr = resolve_chrom(str(chrom), fasta_keys)
        bw_chr = resolve_chrom(str(chrom), bw_keys)

        # Load full chromosome sequence and ATAC track once into RAM
        chrom_seq = genome[fa_chr][:]
        chrom_len = len(chrom_seq)
        chrom_atac = np.nan_to_num(bw.values(bw_chr, 0, bw.chroms(bw_chr), numpy=True), nan=0.0)

        for row in group.itertuples():
            start0 = int(row.start) - 1 if int(row.start) % 10 == 1 else int(row.start)
            end0 = min(int(row.end), chrom_len, len(chrom_atac))

            # 1. DNA sequence at 1 bp resolution -> (4, 10000)
            seq_str = chrom_seq[start0:end0]
            ascii_idx = np.frombuffer(seq_str.encode("ascii"), dtype=np.uint8)
            onehot = base_map[ascii_idx].T  # (4, L)

            # Enforce exact (4, 10000) shape if near chromosome boundary
            if onehot.shape[1] < SEQ_LEN:
                pad_width = SEQ_LEN - onehot.shape[1]
                onehot = np.pad(onehot, ((0, 0), (0, pad_width)), mode="constant")
            elif onehot.shape[1] > SEQ_LEN:
                onehot = onehot[:, :SEQ_LEN]

            # 2. RPGC ATAC signal binned into (1, 200) at 50 bp resolution
            atac_slice = np.log1p(np.maximum(chrom_atac[start0:end0], 0.0))
            atac_chunks = np.array_split(atac_slice, N_BINS)
            atac_binned = np.array([c.mean() for c in atac_chunks], dtype=np.float32)[None, :]

            all_keys.append(row.anchor_key)
            all_dna.append(onehot)
            all_atac.append(atac_binned)

        processed += len(group)
        elapsed = time.time() - t0
        rate = processed / max(elapsed, 1e-6)
        eta = (total_anchors - processed) / max(rate, 1e-6)
        pct = 100.0 * processed / total_anchors

        print(
            f"   [{chrom_idx:02d}/{len(chrom_groups):02d}] {str(chrom):<6} | "
            f"+{len(group):>6,} anchors ({pct:5.1f}% total) | "
            f"Chrom time: {time.time() - c_start:4.1f}s | "
            f"Speed: {rate:,.0f} anchors/s | ETA: {eta:4.1f}s",
            flush=True,
        )

    bw.close()

    print(f"[4/4] Stacking and saving {len(all_keys):,} anchors to {OUT_NPZ}...", flush=True)
    save_start = time.time()
    np.savez(
        OUT_NPZ,
        keys=np.array(all_keys),
        dna=np.stack(all_dna, axis=0),                        # (N, 4, 10000), uint8
        atac=np.stack(all_atac, axis=0).astype(np.float32),   # (N, 1, 200), float32
    )
    size_mb = os.path.getsize(OUT_NPZ) / (1024 ** 2)
    print(
        f"Done! Saved {OUT_NPZ} ({size_mb:.1f} MB) in {time.time() - save_start:.1f}s "
        f"(Total runtime: {time.time() - t0:.1f}s).",
        flush=True,
    )


if __name__ == "__main__":
    main()