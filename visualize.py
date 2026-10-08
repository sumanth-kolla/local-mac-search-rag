"""
visualize.py — 3D scatter plot of ChromaDB embeddings.

Opens the document_catalog collection, pulls all stored vectors (768D),
compresses to 3D using PCA (numpy only — no sklearn needed), and shows
an interactive 3D scatter plot you can rotate with the mouse.

Each dot = one document card. Color = which source file it came from.
Labels show the first 60 chars of the generated card.

Run with: python visualize.py
"""

from pathlib import Path

import chromadb
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers 3D projection

# ── Settings ──────────────────────────────────────────────────────────────────

CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION  = "document_catalog"

# ── Load raw data from ChromaDB ───────────────────────────────────────────────

def load_from_chroma() -> tuple[np.ndarray, list[str], list[str]]:
    """
    Returns:
        embeddings  — shape (n_chunks, 768)
        texts       — document-card text for each row
        sources     — filename for each row
    """
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection(COLLECTION)

    result = col.get(include=["embeddings", "documents", "metadatas"])

    embeddings = np.array(result["embeddings"], dtype=np.float32)  # (n, 768)
    texts      = result["documents"]
    sources    = [source_name(metadata) for metadata in result["metadatas"]]

    return embeddings, texts, sources


def source_name(metadata: dict) -> str:
    """Return a compact file label from document-catalogue metadata."""
    return Path(metadata["path"]).name

# ── PCA: 768D → 3D using only numpy ──────────────────────────────────────────

def pca_3d(embeddings: np.ndarray) -> np.ndarray:
    """Project embeddings onto their first 3 principal components."""
    centered = embeddings - embeddings.mean(axis=0)
    # np.linalg.svd returns U, S, Vt  where rows of Vt are principal components
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ Vt[:3].T   # shape (n, 3)
    return projected

# ── Plot ──────────────────────────────────────────────────────────────────────

COLORS = [
    "#e74c3c",  # red
    "#3498db",  # blue
    "#2ecc71",  # green
    "#f39c12",  # orange
    "#9b59b6",  # purple
    "#1abc9c",  # teal
]


def clean_preview(text: str, max_length: int = 50) -> str:
    """Return a short, literal-safe label for a document card."""
    preview = text[:max_length]
    cleaned = "".join(
        character if character.isprintable() else " "
        for character in preview
    )
    return " ".join(cleaned.split())


def plot_3d(coords: np.ndarray, texts: list[str], sources: list[str]) -> None:
    # Assign a color to each unique source file
    unique_sources = sorted(set(sources))
    color_map = {src: COLORS[i % len(COLORS)] for i, src in enumerate(unique_sources)}
    point_colors = [color_map[s] for s in sources]

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    # Plot each source as a separate scatter so the legend works
    for src in unique_sources:
        mask = np.array([s == src for s in sources])
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            coords[mask, 2],
            c=color_map[src],
            s=80,
            alpha=0.85,
            label=src,
            edgecolors="white",
            linewidths=0.4,
        )

    # Annotate each point with a short text preview
    for i, (x, y, z) in enumerate(coords):
        preview = clean_preview(texts[i])
        ax.text(
            x, y, z, f"  {preview}",
            fontsize=6,
            color="white",
            alpha=0.7,
            parse_math=False,
        )

    # Style
    ax.set_title(
        f"ChromaDB embeddings — {len(texts)} document cards\n"
        f"PCA: 768D → 3D  (collection: {COLLECTION})",
        color="white", fontsize=11, pad=12,
    )
    ax.tick_params(colors="white", labelsize=7)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#444")
    ax.grid(True, color="#333", linewidth=0.4)

    legend = ax.legend(
        loc="upper left", fontsize=9, framealpha=0.3,
        labelcolor="white", facecolor="#111",
    )

    ax.set_xlabel("PC 1", color="white", fontsize=8)
    ax.set_ylabel("PC 2", color="white", fontsize=8)
    ax.set_zlabel("PC 3", color="white", fontsize=8)

    print("Showing 3D plot — drag to rotate, scroll to zoom, close window to exit.")
    plt.tight_layout()
    plt.show()

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"Loading embeddings from collection '{COLLECTION}'...")
    embeddings, texts, sources = load_from_chroma()
    print(f"  {len(texts)} document cards loaded, each with {embeddings.shape[1]} dimensions")

    print("Compressing 768D → 3D with PCA...")
    coords = pca_3d(embeddings)

    # Print variance explained (how much information is kept)
    centered = embeddings - embeddings.mean(axis=0)
    total_var = np.var(centered, axis=0).sum()
    kept_var  = np.var(coords, axis=0).sum()
    pct = 100 * kept_var / total_var
    print(f"  Variance retained in 3D: {pct:.1f}% of original 768D information\n")

    plot_3d(coords, texts, sources)


if __name__ == "__main__":
    main()
