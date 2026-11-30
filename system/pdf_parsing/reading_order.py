

def has_two_columns(page):
    middle = page.width/2
    prose = [b for b in page.text_blocks if sum(c.isalpha() for c in b.text) >= 30
             and .18*page.width <= b.bbox.width <= .55*page.width]
    left = [b for b in prose if b.bbox.x1 <= middle-3]
    right = [b for b in prose if b.bbox.x0 >= middle+3]
    return len(left) >= 2 and len(right) >= 2


def reading_order(page):
    blocks = list(page.text_blocks)
    if not has_two_columns(page):
        return sorted(blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))
    middle = page.width/2
    left = [b for b in blocks if b.bbox.x1 <= middle-3]
    right = [b for b in blocks if b.bbox.x0 >= middle+3]
    columns = {id(b) for b in left+right}
    spanning = sorted([b for b in blocks if id(b) not in columns], key=lambda b: b.bbox.y0)
    output, remaining = [], left+right
    for separator in spanning:
        band = [b for b in remaining if b.bbox.y0 < separator.bbox.y0]
        output.extend(sorted([b for b in band if b.bbox.x1 <= middle-3], key=lambda b: b.bbox.y0))
        output.extend(sorted([b for b in band if b.bbox.x0 >= middle+3], key=lambda b: b.bbox.y0))
        used = {id(b) for b in band}
        remaining = [b for b in remaining if id(b) not in used]
        output.append(separator)
    output.extend(sorted([b for b in remaining if b.bbox.x1 <= middle-3], key=lambda b: b.bbox.y0))
    output.extend(sorted([b for b in remaining if b.bbox.x0 >= middle+3], key=lambda b: b.bbox.y0))
    return output
