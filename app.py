from log import logger

import os
from dotenv import load_dotenv
import io
import base64
import psycopg2
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
os.environ["KERAS_BACKEND"] = "torch"
load_dotenv()
import numpy as np
import keras
from PIL import Image
import flask_monitoringdashboard as dashboard


# ---------------- Config ----------------
UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}
CLASSES = ['desert', 'forest', 'meadow', 'mountain']

app = Flask(__name__)
dashboard.config.init_from(envvar='FLASK_MONITORING_DASHBOARD_CONFIG')
# Make sure that you first configure the dashboard, before binding it to your Flask application


# ---------------- Model ----------------
MODEL_PATH = "models/final_cnn.keras"
if __name__ == "__main__":
    model = keras.saving.load_model(MODEL_PATH, compile=False)

# ---------------- Utils ----------------
def allowed_file(filename: str) -> bool:
    """Vérifie si le nom de fichier possède une extension autorisée.
    La vérification est **insensible à la casse** et ne regarde que la sous-chaîne
    après le dernier point. Dépend de la constante globale `ALLOWED_EXT`.

    Args:
        filename: Nom du fichier soumis (ex. "photo.PNG").

    Returns:
        True si l’extension (ex. "png", "jpg") est dans `ALLOWED_EXT`, sinon False.

    Examples:
        >>> ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}
        >>> allowed_file("img.JPG")
        True
        >>> allowed_file("archive.tar.gz")
        False
    """
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def to_data_url(pil_img: Image.Image, fmt="JPEG", ) -> str:
    """Convertit une image PIL en Data URL base64 affichable dans un <img src="...">.
    L’image est encodée en mémoire (sans I/O disque), sérialisée en base64, puis
    encapsulée comme `data:<mime>;base64,<payload>`. Le type MIME est déduit de `fmt`.

    Args:
        pil_img: Image PIL à encoder.
        fmt: Format d’encodage PIL (ex. "JPEG", "PNG"). Par défaut "JPEG".

    Returns:
        Chaîne Data URL prête à être insérée dans une balise <img>.

    Raises:
        ValueError: si la sauvegarde PIL échoue pour le format demandé.

    Examples:
        >>> url = to_data_url(Image.new("RGB", (10, 10), "red"), fmt="PNG")
        >>> url.startswith("data:image/png;base64,")
        True
    """
    buffer = io.BytesIO()
    pil_img.save(buffer, format=fmt)
    b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{b64}"

def preprocess_from_pil(pil_img: Image.Image, target_size=(224, 224)) -> np.ndarray:
    """Prépare une image PIL pour une prédiction Keras (normalisation + batch).
    Convertit en RGB, normalise en [0, 1] (float32) et ajoute l’axe batch.

    Args:
        pil_img: Image PIL source.

    Returns:
        np.ndarray de forme (1, H, W, 3), dtype float32, valeurs ∈ [0, 1].
    """
    img = pil_img.convert("RGB")
    img_array = np.asarray(img, dtype=np.float32).resize(target_size, Image.Resampling.LANCZOS)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ---------------- Routes ----------------
@app.route("/", methods=["GET"])
def index():
    """Affiche la page d’upload.

    Returns:
        Réponse HTML rendant le template "upload.html".
    """
    return render_template("upload.html")

@app.route("/predict", methods=["POST"])
def predict():
    """Traite l’upload, exécute la prédiction et affiche le résultat.

    Attendu: une requête `multipart/form-data` avec le champ `file`.
    Étapes:
      1) Validation de présence et d’extension du fichier.
      2) Lecture du contenu en mémoire et ouverture en PIL.
      3) Prétraitement -> tenseur (1, H, W, 3).
      4) Prédiction Keras -> probas, top-1 (label, confiance).
      5) Encodage de l’image en Data URL et rendu du template résultat.

    Redirects:
        - Redirige vers "/" si le fichier est manquant ou invalide.

    Returns:
        Réponse HTML rendant "result.html" avec:
        - `image_data_url` : image soumise encodée (base64),
        - `predicted_label` : classe prédite (str),
        - `confidence` : score softmax (float),
        - `classes` : liste des classes (pour les boutons).
    """

    try:
        if "file" not in request.files:
            return redirect("/")
        file = request.files["file"]
        if file.filename == "" or not allowed_file(secure_filename(file.filename)):
            return redirect("/")
        raw = file.read()
        pil_img = Image.open(io.BytesIO(raw))
        img_array = preprocess_from_pil(pil_img)
        probs = model.predict(img_array, verbose=0)[0]
        cls_idx = int(np.argmax(probs))
        label = CLASSES[cls_idx]
        conf = float(probs[cls_idx])
        image_data_url = to_data_url(pil_img, fmt="JPEG")
        # On passe aussi la prédiction à la page résultat pour feedback
        return render_template(
            "result.html",
            image_data_url=image_data_url,
            predicted_label=label,
            confidence=conf,
            classes=CLASSES,
            prediction=label
        )
    except Exception as e:
        logger.error(f"Erreur dans la route /predict : {e}")
        return redirect("/")


@app.route("/feedback", methods=["GET", "POST"])
def feedback_ok():
    """Traite le feedback utilisateur (classe sélectionnée) et affiche confirmation.

    POST : récupère la classe sélectionnée et la prédiction IA, insère en BDD.
    GET : affiche la page de confirmation.
    """
    if request.method == "POST":
        selected_class = request.form.get("selected_class")
        prediction = request.form.get("prediction")
        confidence = request.form.get("confidence")
        image_data_url = request.form.get("image_data_url")
        if selected_class and prediction and image_data_url:
            try:
                conn = psycopg2.connect(
                    dbname=os.getenv("DB_NAME"),
                    user=os.getenv("DB_USER"),
                    password=os.getenv("DB_PASSWORD"),
                    host=os.getenv("DB_HOST"),
                    port=os.getenv("DB_PORT")
                )
                cur = conn.cursor()
                # 1. Insérer le feedback (sans image)
                cur.execute(
                    "INSERT INTO feedback (prediction, feedback, confidence) VALUES (%s, %s, %s) RETURNING id",
                    (prediction, selected_class, confidence)
                )
                feedback_id = cur.fetchone()[0]

                # 2. Extraire le payload base64 de l'image_data_url
                if image_data_url.startswith("data:"):
                    b64_data = image_data_url.split(",", 1)[1]
                else:
                    b64_data = image_data_url
                image_bytes = base64.b64decode(b64_data)

                # 3. Insérer l'image dans la table image
                cur.execute(
                    "INSERT INTO image (data, feedback_id) VALUES (%s, %s)",
                    (psycopg2.Binary(image_bytes), feedback_id)
                )
                conn.commit()
                cur.close()
                conn.close()
                logger.info(f"Feedback inséré avec succès, id={feedback_id}")
            except Exception as e:
                logger.error(f"Erreur insertion feedback: {e}")
    return render_template("feedback_ok.html")
dashboard.bind(app)
if __name__ == "__main__":
    app.run(debug=True)
