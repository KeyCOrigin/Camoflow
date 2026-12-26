from torch.nn import functional as F


def decode_b2_with_boundary(model, grids, head=None):
    """Exact B2 decoder route, returning hmu_2 output for optional training head."""
    sf, mf, lf = grids
    lms = model.siu_5(l=model.tra_5(lf[3]), m=model.tra_5(mf[3]), s=model.tra_5(sf[3]))
    x = model.hmu_5(lms)
    lms = model.siu_4(l=model.tra_4(lf[2]), m=model.tra_4(mf[2]), s=model.tra_4(sf[2]))
    x = model.hmu_4(
        lms
        + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False)
    )
    lms = model.siu_3(l=model.tra_3(lf[1]), m=model.tra_3(mf[1]), s=model.tra_3(sf[1]))
    x = model.hmu_3(
        lms
        + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False)
    )
    lms = model.siu_2(l=model.tra_2(lf[0]), m=model.tra_2(mf[0]), s=model.tra_2(sf[0]))
    x = model.hmu_2(
        lms
        + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False)
    )
    boundary_logits = head(x) if head is not None else None
    logits = model.predictor(model.tra_1(x))
    return logits, x, boundary_logits
