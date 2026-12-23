import os
from collections import Counter

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm.auto import tqdm


def _rg_may_contain(pf, rg, col_idx, lang):
    """Use row-group min/max statistics to skip groups that cannot hold `lang`."""
    try:
        st = pf.metadata.row_group(rg).column(col_idx).statistics
        if st is not None and st.has_min_max:
            lo, hi = st.min, st.max
            if isinstance(lo, bytes):
                lo, hi = lo.decode(), hi.decode()
            return lo <= lang <= hi
    except Exception:
        pass
    return True


def scan_language(fs, files, lang="vi"):
    """Return a DataFrame (file, row_group, n_lang, n_rows) for row groups that contain `lang`.
    Reads only the small `language` column, never the audio."""
    hits = []
    for f in tqdm(files, desc="Scan shards"):
        with fs.open(f, "rb", block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh)
            # Parquet leaf columns differ from Arrow columns (the audio struct expands
            # into several leaves), so locate `language` by its path.
            leaf_paths = [pf.schema.column(i).path for i in range(len(pf.schema))]
            col_idx = leaf_paths.index("language")
            for rg in range(pf.num_row_groups):
                if not _rg_may_contain(pf, rg, col_idx, lang):
                    continue
                t = pf.read_row_group(rg, columns=["language"])
                n = pc.sum(pc.cast(pc.equal(t["language"], lang), "int64")).as_py() or 0
                if n:
                    hits.append((f, rg, n, t.num_rows))
    return pd.DataFrame(hits, columns=["file", "row_group", "n_lang", "n_rows"])


def read_metadata(fs, hits, lang="vi"):
    """Read every column except audio for the matching rows."""
    parts = []
    for f, grp in tqdm(hits.groupby("file"), desc="Metadata"):
        with fs.open(f, "rb", block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh)
            cols = [c for c in pf.schema_arrow.names if c != "audio"]
            for rg in grp["row_group"]:
                t = pf.read_row_group(int(rg), columns=cols)
                t = t.filter(pc.equal(t["language"], lang))
                df = t.to_pandas()
                df["_file"], df["_row_group"] = f, int(rg)
                parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def export_audio(fs, hits, out_dir, lang="vi", caps=None, group_cols=("split", "label", "spoof_type"), keep=None):
    """Write the embedded audio bytes of matching rows to out_dir/<split>/<utterance_id>.<ext>.

    caps: dict split -> max files per (split, label, spoof_type) group; None or missing = no cap.
    Returns a DataFrame of the saved files (metadata + relative path)."""
    caps = caps or {}
    counts = Counter()
    saved = []
    for f, grp in tqdm(hits.groupby("file"), desc="Audio"):
        with fs.open(f, "rb", block_size=4 << 20) as fh:
            pf = pq.ParquetFile(fh)
            for rg in grp["row_group"]:
                t = pf.read_row_group(int(rg))
                t = t.filter(pc.equal(t["language"], lang))
                if keep is not None:
                    t = t.filter(pc.is_in(t["utterance_id"], value_set=pa.array(sorted(keep))))
                for row in t.to_pylist():
                    key = tuple(row.get(c) for c in group_cols)
                    cap = caps.get(row.get("split"))
                    if cap is not None and counts[key] >= cap:
                        continue
                    audio = row.pop("audio")
                    if isinstance(audio, dict):
                        data, src = audio.get("bytes"), audio.get("path") or ""
                    else:
                        data, src = audio, ""
                    if not data:
                        continue
                    ext = os.path.splitext(src)[1] or ".flac"
                    rel = os.path.join(str(row.get("split")), f"{row['utterance_id']}{ext}")
                    path = os.path.join(out_dir, rel)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "wb") as w:
                        w.write(data)
                    counts[key] += 1
                    row["path"] = rel
                    saved.append(row)
    return pd.DataFrame(saved)
