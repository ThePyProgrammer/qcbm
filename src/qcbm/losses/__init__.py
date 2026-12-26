def mse(probs, target):
    loss = ((probs - target) ** 2).sum()
    return loss

