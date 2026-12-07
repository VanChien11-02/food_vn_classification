"""Keep one active image and its results in the current Streamlit session."""

from hashlib import sha256


class ImageSession:
    def __init__(self):
        self._digest = None
        self.image = None
        self.predictions = {}
        self.views = None

    def set_image(self, content, decode):
        digest = sha256(content).digest() if content is not None else None
        if digest == self._digest:
            return
        self._digest = None
        self.image = None
        self.predictions.clear()
        self.views = None
        if content is not None:
            self.image = decode(content)
            self._digest = digest

    def predict(self, model, run):
        if self.image is None:
            return None
        if model not in self.predictions:
            self.predictions[model] = run(model, self.image)
        return self.predictions[model]
