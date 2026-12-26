from PIL import Image, ImageDraw
from pennylane import numpy as np


def decode_emoji(bits: list):

    bits = [int(b) for b in bits]

    eyes = bits[0] * 2 + bits[1]
    mouth = bits[2] * 2 + bits[3]
    blush = bits[4]
    color = bits[5] * 2 + bits[6]
    brows = bits[7] * 2 + bits[8]

    colors = [
        "#FFD447",
        "#FFA94D",
        "#A8E6A3",
        "#C4B5FD"
    ]

    img = Image.new("RGB", (64, 64), "white")
    draw = ImageDraw.Draw(img)

    # Face
    draw.ellipse(
        (3, 3, 61, 61),
        fill=colors[color]
    )

    # Eyes
    for x in [21, 43]:

        if eyes == 0:
            draw.ellipse(
                (x-3, 21, x+3, 29),
                fill="black"
            )

        elif eyes == 1:
            draw.arc(
                (x-6, 18, x+6, 30),
                180, 360,
                fill="black", width=3
            )

        elif eyes == 2:
            draw.ellipse(
                (x-6, 19, x, 25),
                fill="red"
            )
            draw.ellipse(
                (x, 19, x+6, 25),
                fill="red"
            )
            draw.polygon(
                [(x-6, 23), (x+6, 23), (x, 32)],
                fill="red"
            )

        else:
            draw.line(
                (x-4, 21, x+4, 29),
                fill="black", width=2
            )
            draw.line(
                (x+4, 21, x-4, 29),
                fill="black", width=2
            )

    # Mouth
    if mouth == 0:
        draw.arc(
            (18, 28, 46, 49),
            0, 180,
            fill="black", width=3
        )

    elif mouth == 1:
        draw.arc(
            (20, 40, 44, 55),
            180, 360,
            fill="black", width=3
        )

    elif mouth == 2:
        draw.ellipse(
            (26, 36, 38, 49),
            fill="black"
        )

    else:
        draw.line(
            (22, 43, 42, 43),
            fill="black", width=3
        )

    # Blush
    if blush:
        for x in [13, 51]:
            draw.ellipse(
                (x-5, 32, x+5, 38),
                fill="#F58C83"
            )

    # Eyebrows
    if brows != 0:

        for x, direction in [(21, 1), (43, -1)]:

            tilt = {
                1: 0,
                2: 4,
                3: -4
            }[brows]

            draw.line(
                (
                    x-5, 15-direction*tilt,
                    x+5, 15+direction*tilt
                ),
                fill="black", width=2
            )

    return np.asarray(img)

def find_valid_emojis():
    valid_emojis = []
    for i in range(2**9):
        bits = [int(b) for b in f"{i:09b}"]

        eyes = bits[0] * 2 + bits[1]
        mouth = bits[2] * 2 + bits[3]
        blush = bits[4]
        color = bits[5] * 2 + bits[6]
        brows = bits[7] * 2 + bits[8]

        happy = (
            eyes in [0, 1]
            and mouth == 0
            and brows in [0, 1]
        )

        loving = (
            eyes == 2
            and mouth == 0
            and blush == 1
        )

        sad = (
            eyes == 0
            and mouth == 1
            and blush == 0
            and brows == 3
        )

        shocked = (
            eyes in [0, 3]
            and mouth == 2
            and brows in [0, 1]
        )

        if happy or loving or sad or shocked:
            valid_emojis.append(i)
    
    return valid_emojis
        


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    bits = [1, 0, 0, 0, 1, 0, 0, 0, 0]

    plt.imshow(decode_emoji(bits))
    plt.axis("off")
    plt.show()