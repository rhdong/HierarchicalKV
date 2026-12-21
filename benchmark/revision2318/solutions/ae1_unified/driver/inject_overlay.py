"""Add the isolated C8 experiment without replacing any core implementation."""

from pathlib import Path
import textwrap


def inject(tree: Path) -> list[str]:
    here = Path(__file__).resolve().parent
    additions = [
        (
            "include/merlin/core_kernels/update_score.cuh",
            "template <typename K, typename V, typename S, int Strategy>\n"
            "struct SelectUpdateScoreKernel {",
            "fused_kernel.inc",
        ),
        (
            "include/merlin_hashtable.cuh",
            "  /**\n   * @brief Alias of `assign_scores`.\n   */\n"
            "  void assign(const size_type n,",
            "fused_methods.inc",
        ),
    ]
    # Stage all changes before writing: an incompatible core must fail closed.
    pending = []
    for relative, anchor, snippet in additions:
        path = tree / relative
        original = path.read_text()
        if original.count(anchor) != 1:
            raise ValueError(f"C8 insertion anchor changed: {relative}")
        if "fused_find_assign_kernel" in original or "find_and_assign_scores" in original:
            raise ValueError(f"C8 overlay already present or conflicting: {relative}")
        if relative.endswith("update_score.cuh") and "HkvFastBucketDiv" not in original:
            raise ValueError("C8 requires the reviewed generic fast bucket division")
        snippet_text = (here / snippet).read_text()
        if snippet == "fused_methods.inc":
            snippet_text = textwrap.indent(snippet_text, "  ")
        pending.append((path, original.replace(anchor, snippet_text + "\n" + anchor)))
    for path, contents in pending:
        path.write_text(contents)
    return [relative for relative, _, _ in additions]
