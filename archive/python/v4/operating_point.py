"""Apply the selected confidence threshold to predicted names."""

def apply(rows,threshold):
    output=[]
    for r in rows:
        row=dict(r)
        if row.get("speaker") and row["confidence"]<threshold:
            row.update(speaker=None,threshold=threshold,
                confidence_basis="Named candidate score before the validation-selected abstention threshold.")
        output.append(row)
    return output


