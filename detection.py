#import datasets
#from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
#ds = load_dataset("textdetox/multilingual_paradetox")

import csv
from collections import deque, Counter, defaultdict
from difflib import SequenceMatcher
from classify import tokenize, mark_negation, TOKEN_PATTERN, PUNCTUATION

# Algoritmo Aho-Corasick para encontrar varias palabras o frases dentro de un comentario sin tener que recorrer el 
# comentario completo por cada palabra que se quiere buscar.
class AhoCorasick:
    def __init__(self):
        self.trie = [{}]
        self.fail = [0]
        self.output = [[]]

    # Se agrega cada palabra o frase al trie al recorrerla caracter por caracter,
    # si el caracter no existe en el trie se crea un nuevo nodo, si ya existe se continua con el siguiente caracter
    def add_word(self, word):
        word = word.lower().strip()
        if not word:
            return
        state = 0
        for char in word:
            if char not in self.trie[state]:
                self.trie[state][char] = len(self.trie)
                self.trie.append({})
                self.fail.append(0)
                self.output.append([])
            state = self.trie[state][char]
        if word not in self.output[state]:
            self.output[state].append(word)

    # Se construyen los enlaces de fallo y utiliza BFS para recorrer el trie. Nos permite 
    # saber a qué nodo ir si no encontramos el caracter que estamos buscando en el nodo actual.
    def build(self):
        queue = deque(self.trie[0].values())
        while queue:
            current = queue.popleft()
            for char, next_state in self.trie[current].items():
                queue.append(next_state)
                fallback = self.fail[current]
                while fallback != 0 and char not in self.trie[fallback]:
                    fallback = self.fail[fallback]
                self.fail[next_state] = self.trie[fallback].get(char, 0)
                self.output[next_state].extend(self.output[self.fail[next_state]])

    # Se recorre el comentario caracter por caracter buscando las palabras del trie. Cuando no se encuentra un caracter
    # se sigue el enlace de fallo hasta encontrar un nodo que tenga el caracter o llegar al nodo raíz. Se verifica que
    # las palabras sean completas y no parte de otras palabras, y se devuelven los matches encontrados.
    def search(self, text):
        state = 0
        matches = []
        lower_text = text.lower()
        for i, char in enumerate(lower_text):
            while state != 0 and char not in self.trie[state]:
                state = self.fail[state]
            state = self.trie[state].get(char, 0)
            for pattern in self.output[state]:
                start = i - len(pattern) + 1
                end = i + 1  
                before_ok = start == 0 or lower_text[start - 1] == " "
                after_ok = end == len(lower_text) or lower_text[end] == " "
                if before_ok and after_ok:
                    matches.append({"segment": text[start:end], "start": start, "end": end})
        return sorted(matches, key=lambda match: (match["start"], match["end"]))   

# Se procesa el comentario como en el clasificador, convirtiendo las palabtas a minusculas, eliminando puntuación y marcando negaciones. 
# Se devuelve el comentario normalizado y un diccionario con las posiciones de cada palabra en el comentario original. Se guardan las posiciones 
# originales de las palabras para poder devolver los matches encontrados en el comentario original y no en el normalizado.
def normalize(comment):
    original = list(TOKEN_PATTERN.finditer(comment.lower().replace("’", "'")))
    marked = mark_negation([m.group() for m in original])
    words, positions = [], {}
    offset = 0
    for match, word in zip(original, marked):
        if word in PUNCTUATION:
            continue
        positions[offset] = (match.start(), match.end())
        positions[offset + len(word) - 1] = (match.start(), match.end())
        words.append(word.lower())
        offset += len(word) + 1
    return " ".join(words), positions

# Se construye el detector a partir del modelo entrenado, agregando al trie las palabras o frases con peso mayor al umbral.
# Solo se agregan al trie los n-gramas con peso positivo y mayor o igual al umbral, para evitar que se detecten palabras o frases que no son relevantes para la detección de toxicidad.
def build_detector(model, min_weight=0.5):
    weights = model["weights"] if isinstance(model, dict) else model.w
    detector = AhoCorasick()
    detector.weights = {}
    for pattern, weight in weights.items():
        if weight > 0 and weight >= min_weight:
            # NOT_stupid es un token; you_are es un bigrama.
            phrase = pattern.replace("NOT_", "NOT~").replace("_", " ").replace("NOT~", "NOT_").lower()
            detector.add_word(phrase)
            detector.weights[phrase] = (pattern, weight)
    detector.build()
    return detector

# Se utiliza Aho-Corasick para detectar palabras o frases tóxicas en un comentario, devolviendo una lista de diccionarios con la palabra o frase detectada, su posición en el comentario original, el patrón y el peso asociado. 
# Se normaliza el comentario y se buscan los matches en el texto normalizado, luego se traducen las posiciones de los matches al comentario original utilizando el diccionario de posiciones.
def detect_toxic_words(comment, model, detector):
    normalized, positions = normalize(comment)
    results = []
    for match in detector.search(normalized):
        start = positions[match["start"]][0]
        end = positions[match["end"] - 1][1]
        pattern, weight = detector.weights[match["segment"]]
        results.append({"segment": comment[start:end], "start": start,
                        "end": end, "pattern": pattern, "weight": weight})
    return results

# Se leen los pares (comentario toxico, version neutral) que genera hugging_face_download.py
def load_pairs(path):
    """CSV with columns: toxic,neutral"""
    with open(path, encoding="utf-8", newline="") as csv_file:
        return [(row["toxic"], row["neutral"]) for row in csv.DictReader(csv_file)]

# Se divide el texto en palabras utilizando la misma expresión regular que se utiliza en el clasificador, y se eliminan las palabras que son puntuación. Se devuelve una lista de palabras.
def words(text):
    return [word for word in tokenize(text) if word not in PUNCTUATION]

# Se compara el comentario toxico con su version neutral del dataset para identificar que palabras fueron eliminadas o reemplazadas.
# Estas palabras se toman como referencia aproximada de las palabras tóxicas que deberían ser detectadas por el modelo. 
# Se devuelve un conjunto con los índices de las palabras que fueron eliminadas o reemplazadas.
def reference_words(toxic, neutral):
    a, b = words(toxic), words(neutral)
    reference = set()
    for tag, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            reference.update(range(i, j))
    return reference

# Se evalua que tan buena es la deteccion de palabras toxicas comparando las palabras encontradas por Aho-Corasick
# con las palabras que fueron eliminadas o reemplazadas en la version neutral del comentario. 
# Se unen los segmentos que se sobreponen para evitar contar una misma palabra varias veces, y se comparan los indices de las palabras detectadas con los indices de las palabras de referencia.
def evaluate_detection(pairs, model, detector):
    tp = fp = fn = 0
    for toxic, neutral in pairs:
        reference = reference_words(toxic, neutral)
        matches = detect_toxic_words(toxic, model, detector)
        spans = []
        for m in matches:
            if spans and m["start"] <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], m["end"])
            else:
                spans.append([m["start"], m["end"]])
        predicted = set()
        index = 0
        tokens = (m for m in TOKEN_PATTERN.finditer(toxic.lower().replace("’", "'"))
                  if m.group() not in PUNCTUATION)
        for i, token in enumerate(tokens):
            while index < len(spans) and spans[index][1] <= token.start():
                index += 1
            if index < len(spans) and spans[index][0] < token.end():
                predicted.add(i)
        tp += len(predicted & reference)
        fp += len(predicted - reference)
        fn += len(reference - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}

# Se pruebas diferentes valores de peso minimo para ver como afectan a la cantidad y calidad de las palabras toxicas detectadas.
# Para cada valor se contruye un detector y se evalua su desempeño en el conjunto de validación.
# Se selecciona el peso minimo que obtiene el mayor F1 tomando en cuenta la precision como criterio de desempate. 
def tune_min_weight(validation_pairs, model, thresholds=(0.1, 0.25, 0.5, 0.75, 1.0)):
    pairs = list(validation_pairs)
    results = []
    for threshold in thresholds:
        detector = build_detector(model, threshold)
        result = evaluate_detection(pairs, model, detector)
        results.append({"min_weight": threshold, **result})
    return max(results, key=lambda r: (r["f1"], r["precision"])), results

# Se contruye un diccionario de posibles reemplazo a partir de los pares de comentarios toxicos y sus versiones neutrales.
# Se utiliza SequenceMatcher para identificar que palabras fueron eliminadas o reemplazadas en la version neutral del comentario. 
# Obtenemos posibles reemplazos del propio dataset.
def mine_lexicon(train_pairs):
    lexicon = defaultdict(Counter)
    for toxic, neutral in train_pairs:
        a, b = words(toxic), words(neutral)
        for tag, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag in ("replace", "delete"):
                lexicon[" ".join(a[i:j])][" ".join(b[k:l])] += 1
    return {old: dict(counts) for old, counts in lexicon.items()}

# Se buscan en el lexicon los posibles reemplazos de un segmento de texto
# Se ordenan los reemplazos de acuerdo a la cantidad de veces que aparecen en el dataset y se regresan los mas frecuentes.
def generate_candidates(segment, lexicon, limit=5):
    key = " ".join(words(segment))
    counts = lexicon.get(key, {})
    return [replacement for replacement, _ in Counter(counts).most_common(limit)]

# Se toman ejemplos del datset para mostrar el funcionamiento de la deteccion. Para cada ejemplo se guarda el comentario toxico 
# y su version neutral y las palabras o frases toxicas detectadas por nuestro algoritmo. Se limita la cantidad de ejemplos
# Esto es para el reporte
def report_examples(pairs, model, detector, limit=10):
    examples = []
    for toxic, neutral in pairs:
        examples.append({"toxic": toxic, "neutral": neutral,
                         "detected": detect_toxic_words(toxic, model, detector)})
        if len(examples) >= limit:
            break
    return examples
