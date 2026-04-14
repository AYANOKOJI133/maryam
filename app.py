from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for

from mri_interface import (
    CAH_IMAGE_ORDER,
    CLASSES,
    KMEANS_IMAGE_ORDER,
    build_kmeans_class_bundle,
    get_cnn_artifacts,
    get_kmeans_binary_artifacts,
    predict_uploaded_image,
    predict_kmeans_binary_image,
    run_cah_pipeline,
    run_kmeans_pipeline,
)


BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["SECRET_KEY"] = "brain-tumor-mri-demo"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/learn")
def learn():
    anatomy_cards = [
        {
            "title": "Lobes Du Cerveau",
            "subtitle": "Frontaux, pariétaux, temporaux et occipitaux",
            "text": "Chaque lobe participe à des fonctions majeures: motricité, langage, perception sensorielle, mémoire et vision.",
            "image": "generated/kmeans/etape3_segmentation_tumor.png",
        },
        {
            "title": "Sections MRI",
            "subtitle": "Axiale, coronale et sagittale",
            "text": "Les coupes MRI permettent d'observer la structure cérébrale sous plusieurs angles pour localiser une lésion ou une anomalie.",
            "image": "generated/kmeans/etape2_pretraitement.png",
        },
        {
            "title": "Système Ventriculaire",
            "subtitle": "Circulation du liquide céphalo-rachidien",
            "text": "Le LCR protège le cerveau et participe à l'équilibre chimique. Une déformation des ventricules peut être un signe indirect de pathologie.",
            "image": "generated/cnn/cnn_confusion_matrix.png",
        },
        {
            "title": "Segmentation Tumorale",
            "subtitle": "Détection assistée par image",
            "text": "La segmentation met en évidence la zone suspecte pour comparer tissu sain et tissu tumoral avant la phase de classification.",
            "image": "generated/kmeans_binary/etape3_segmentation_classes.png",
        },
    ]

    mri_gallery = [
        "generated/kmeans/etape3_segmentation_classes.png",
        "generated/kmeans_binary/etape6_nuages_3phases.png",
        "generated/cah/cah_visualisation_clusters_pca.png",
        "generated/cnn/cnn_accuracy.png",
        "generated/cnn/cnn_loss.png",
        "generated/kmeans_binary/etape7_evaluation.png",
    ]

    facts = [
        ("Cortex Cerebral", "Centre du raisonnement, du langage et de la planification."),
        ("Cervelet", "Coordination des mouvements, posture et précision motrice."),
        ("Tronc Cerebral", "Respiration, rythme cardiaque et fonctions vitales."),
        ("Systeme Limbique", "Emotion, mémoire et apprentissage."),
    ]

    return render_template(
        "learn.html",
        anatomy_cards=anatomy_cards,
        mri_gallery=mri_gallery,
        facts=facts,
    )


@app.route("/dashboard")
def index():
    return render_template(
        "index.html",
        classes=CLASSES,
        cah_outputs=CAH_IMAGE_ORDER,
        kmeans_outputs=KMEANS_IMAGE_ORDER,
    )


@app.route("/method/<method_name>", methods=["GET", "POST"])
def method_page(method_name):
    if method_name == "kmeans":
        try:
            bundle = run_kmeans_pipeline()
        except Exception as exc:
            flash(f"Execution CAMU impossible: {exc}", "error")
            return redirect(url_for("landing"))
        return render_template(
            "method.html",
            method_name=method_name,
            page_title="CAMU / K-Means",
            classes=CLASSES,
            bundle=bundle,
            prediction=None,
        )

    if method_name == "cnn":
        force_retrain = request.method == "POST" and request.form.get("action") == "retrain"
        try:
            bundle = get_cnn_artifacts(force_retrain=force_retrain)
        except Exception as exc:
            flash(f"Execution CNN impossible: {exc}", "error")
            return redirect(url_for("landing"))
        return render_template(
            "method.html",
            method_name=method_name,
            page_title="Neural Network (CNN)",
            classes=CLASSES,
            bundle=bundle,
            prediction=None,
        )

    if method_name == "kmeans2":
        force_rerun = request.method == "POST" and request.form.get("action") == "rerun"
        try:
            bundle = get_kmeans_binary_artifacts(force_rerun=force_rerun)
        except Exception as exc:
            flash(f"Execution K-Means k=2 impossible: {exc}", "error")
            return redirect(url_for("landing"))
        return render_template(
            "method.html",
            method_name=method_name,
            page_title="K-Means Binary (k = 2)",
            classes=["tumor", "no_tumor"],
            bundle=bundle,
            prediction=None,
        )

    if method_name == "cah":
        try:
            bundle = run_cah_pipeline()
        except Exception as exc:
            flash(f"Execution CAH impossible: {exc}", "error")
            return redirect(url_for("landing"))
        return render_template(
            "method.html",
            method_name=method_name,
            page_title="CAH / Hierarchical Classification",
            classes=CLASSES,
            bundle=bundle,
            prediction=None,
        )

    return redirect(url_for("landing"))


@app.route("/method/kmeans/<class_name>")
def kmeans_class_page(class_name):
    try:
        bundle = build_kmeans_class_bundle(class_name)
    except Exception as exc:
        flash(f"Affichage de la classe impossible: {exc}", "error")
        return redirect(url_for("method_page", method_name="kmeans"))

    return render_template(
        "kmeans_class.html",
        page_title=f"K-Means - {bundle['class_label']}",
        classes=CLASSES,
        bundle=bundle,
    )


@app.route("/cnn/predict", methods=["POST"])
def cnn_predict():
    file = request.files.get("image")
    if not file or not file.filename:
        flash("Veuillez choisir une image MRI avant de lancer la prediction.", "error")
        return redirect(url_for("method_page", method_name="cnn"))

    try:
        prediction = predict_uploaded_image(file)
        bundle = get_cnn_artifacts()
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("method_page", method_name="cnn"))
    except Exception as exc:
        flash(f"Prediction impossible: {exc}", "error")
        return redirect(url_for("method_page", method_name="cnn"))

    return render_template(
        "method.html",
        method_name="cnn",
        page_title="Neural Network (CNN)",
        classes=CLASSES,
        bundle=bundle,
        prediction=prediction,
    )


@app.route("/kmeans2/predict", methods=["POST"])
def kmeans2_predict():
    file = request.files.get("image")
    if not file or not file.filename:
        flash("Veuillez choisir une image MRI avant de lancer la prediction.", "error")
        return redirect(url_for("method_page", method_name="kmeans2"))

    try:
        prediction = predict_kmeans_binary_image(file)
        bundle = get_kmeans_binary_artifacts()
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("method_page", method_name="kmeans2"))
    except Exception as exc:
        flash(f"Prediction K-Means k=2 impossible: {exc}", "error")
        return redirect(url_for("method_page", method_name="kmeans2"))

    return render_template(
        "method.html",
        method_name="kmeans2",
        page_title="K-Means Binary (k = 2)",
        classes=["tumor", "no_tumor"],
        bundle=bundle,
        prediction=prediction,
    )


if __name__ == "__main__":
    app.run(debug=True)
