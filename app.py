from flask import Flask, render_template, request
import cv2
import torch
from colorizers import *

app = Flask(__name__)

# load pretrained model

colorizer = siggraph17(pretrained=True).eval()

@app.route("/", methods=["GET", "POST"])
def index():


    if request.method == "POST":

        file = request.files["image"]

        input_path = "static/input.jpg"
        output_path = "static/output.jpg"

        file.save(input_path)
        img = cv2.imread(input_path)
        img = cv2.convertScaleAbs(img, alpha=1.3, beta=20)
        cv2.imwrite(input_path, img)

    # load image
        img = load_img(input_path)


    # preprocess
        (tens_l_orig, tens_l_rs) = preprocess_img(img, HW=(256,256))

    # run model
        out_img = postprocess_tens(
            tens_l_orig,
            colorizer(tens_l_rs).cpu()
        )

        cv2.imwrite(output_path, (out_img*255).astype("uint8"))

        return render_template(
            "index.html",
            input_image=input_path,
            output_image=output_path
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
