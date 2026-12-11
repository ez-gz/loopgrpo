"""Read a recheck_v2 sheet back from its problem text.

The generator does not say which line it corrupted, and where the fault sits is
the question the depth map asks (results/depth_map.md): does an extra pass buy
finding the line, or redoing its sum? Every line is recomputed here from the
earlier results as printed, which is the rule the sheet states, so exactly one
line disagrees with its printed result: the faulty one.
"""
import re

_LINE = re.compile(r"^Line (\d+): (.+?) ([×+\-−]) (.+?) = ([\d,]+)$", re.MULTILINE)
_REF = re.compile(r"the result of line (\d+)")


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def fault(problem: str) -> dict:
    """The sheet's length, its faulty line and what that line computes.

    Returns n_lines, fault_line, fault_op (`×`, `+` or `-`), fault_refs (how many
    of its two operands are earlier results), fault_digits (digits of its two
    operands, longer first, as `4x2`) and corrected (the right result).
    Raises ValueError unless exactly one line is wrong.
    """
    printed, wrong = {}, []
    for m in _LINE.finditer(problem):
        i, a, op, b, shown = int(m[1]), m[2], m[3], m[4], _num(m[5])
        if i != len(printed) + 1:
            raise ValueError(f"line {i} follows line {len(printed)}")
        vals, refs = [], 0
        for operand in (a, b):
            ref = _REF.fullmatch(operand)
            refs += bool(ref)
            vals.append(printed[int(ref[1])] if ref else _num(operand))
        x, y = vals
        value = x * y if op == "×" else x + y if op == "+" else x - y
        if value != shown:
            digits = sorted((len(str(x)), len(str(y))), reverse=True)
            wrong.append({"fault_line": i, "fault_op": "-" if op == "−" else op,
                          "fault_refs": refs, "fault_digits": f"{digits[0]}x{digits[1]}",
                          "corrected": value})
        printed[i] = shown
    if len(wrong) != 1:
        raise ValueError(f"{len(wrong)} wrong lines in a sheet of {len(printed)}")
    return {"n_lines": len(printed), **wrong[0]}
