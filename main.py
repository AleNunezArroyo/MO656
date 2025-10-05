import json
import pickle
import pprint
import random
import re
from itertools import combinations, permutations
from sentence_transformers import SentenceTransformer, util
import spacy
import sys
from transformers import pipeline
import torch

# =====================================================================
# SECCIÓN 0: CLASE LOGGER PARA GUARDAR SALIDA EN ARCHIVO
# =====================================================================

class Logger(object):
    def __init__(self, filename="log_proceso_perturbacion.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        if self.log:
            self.log.close()
            self.log = None

# =====================================================================
# SECCIÓN 1: FUNCIONES DE CARGA Y BÚSQUEDA EN EL KG
# =====================================================================

def load_pickle(filepath):
    """Carga un archivo .pickle y maneja errores."""
    print(f"Cargando grafo desde: {filepath}...")
    try:
        with open(filepath, "rb") as f: data = pickle.load(f)
        print("¡Grafo cargado!")
        return data
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en: {filepath}")
        return None

def load_json(filepath):
    """Carga un archivo .json y maneja errores."""
    print(f"Cargando claims desde: {filepath}...")
    try:
        with open(filepath, "r", encoding="utf-8") as f: data = json.load(f)
        print("¡Claims cargados!")
        return data
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en: {filepath}")
        return None

def get_entity_types(kg, entity_name):
    """Obtiene la lista de tipos para una entidad en el KG."""
    if isinstance(entity_name, str) and entity_name in kg and 'type' in kg[entity_name]:
        return kg[entity_name]['type']
    return []

def find_triple_from_entities_v2(kg, entity_set):
    """Fallback: Devuelve el PRIMER triple que encuentra para una entidad."""
    if not entity_set: return None, None, None
    main_entity = entity_set[0]
    if main_entity in kg:
        for rel, objs in kg[main_entity].items():
            if objs: return main_entity, rel, objs[0]
    return None, None, None

def get_all_candidate_triples(kg, entity_set):
    """Encuentra TODOS los triples que conectan cualquier par de entidades en el set."""
    candidates = set()
    if len(entity_set) < 2: return []
    for e1, e2 in combinations(entity_set, 2):
        if isinstance(e1, str) and e1 in kg:
            for rel, objs in kg[e1].items():
                if e2 in objs: candidates.add((e1, rel, e2))
        if isinstance(e2, str) and e2 in kg:
            for rel, objs in kg[e2].items():
                if e1 in objs: candidates.add((e2, rel, e1))
    return list(candidates)

def extract_textual_relation(claim_text, entity_set, nlp):
    """Analiza la gramática de la oración para extraer la relación principal."""
    clean_claim = claim_text
    for entity in entity_set:
        if isinstance(entity, str):
            clean_claim = clean_claim.replace(entity.replace('_', ' '), '')
    
    doc = nlp(clean_claim.lower().replace('?', '').replace('!', ''))
    
    intro_verbs = {"know", "hear", "think", "remember", "believe", "agree", "see"}
    relation_parts = []
    main_verb_found = False

    for token in doc:
        if token.pos_ == 'VERB' and token.lemma_ not in intro_verbs:
            relation_parts.append(token.lemma_)
            for child in token.children:
                if child.dep_ in ('dobj', 'attr', 'acomp'):
                    relation_parts.append(child.lemma_)
                elif child.dep_ == 'prep':
                    relation_parts.append(child.text)
                    for pobj in child.children:
                        if pobj.dep_ == 'pobj':
                            relation_parts.append(pobj.lemma_)
            main_verb_found = True
            break
            
    if not main_verb_found:
        root = next((token for token in doc if token.dep_ == "ROOT"), None)
        if root: relation_parts.append(root.lemma_)

    return " ".join(relation_parts).strip()

def find_best_semantic_triple(kg, claim_text, entity_set, model, nlp):
    """Usa búsqueda semántica para encontrar el mejor triple entre un par de entidades."""
    candidate_triples = get_all_candidate_triples(kg, entity_set)
    if not candidate_triples: return find_triple_from_entities_v2(kg, entity_set)

    text_relation = extract_textual_relation(claim_text, entity_set, nlp)
    if not text_relation: return candidate_triples[0]
    
    relations_from_kg = [t[1].replace('~', '') for t in candidate_triples]
    text_embedding = model.encode(text_relation, convert_to_tensor=True)
    relation_embeddings = model.encode(relations_from_kg, convert_to_tensor=True)
    hits = util.semantic_search(text_embedding, relation_embeddings, top_k=1)
    
    if not hits or not hits[0]: return candidate_triples[0]
    
    best_triple = candidate_triples[hits[0][0]['corpus_id']]
    print(f"  - ¡ÉXITO SEMÁNTICO! Mejor coincidencia: '{best_triple[1]}'. Triple seleccionado: {best_triple}")
    return best_triple

def find_best_triple_for_single_entity(kg, claim_text, entity, model, nlp):
    """Usa búsqueda semántica para encontrar el mejor hecho para una sola entidad."""
    if not isinstance(entity, str) or entity not in kg: return None, None, None
    candidate_triples = [(entity, rel, obj) for rel, objs in kg[entity].items() for obj in objs]
    if not candidate_triples: return None, None, None
    
    text_relation = extract_textual_relation(claim_text, [entity], nlp)
    if not text_relation: return candidate_triples[0]
    print(f"  - Relación extraída del texto (mejorada): '{text_relation}'")

    relations_from_kg = [t[1].replace('~', '') for t in candidate_triples]
    text_embedding = model.encode(text_relation, convert_to_tensor=True)
    relation_embeddings = model.encode(relations_from_kg, convert_to_tensor=True)
    hits = util.semantic_search(text_embedding, relation_embeddings, top_k=1)
    
    if not hits or not hits[0]: return candidate_triples[0]
        
    best_triple = candidate_triples[hits[0][0]['corpus_id']]
    print(f"  - ¡ÉXITO SEMÁNTICO (UNA ENTIDAD)! Mejor coincidencia: '{best_triple[1]}'. Triple seleccionado: {best_triple}")
    return best_triple

def find_fact_chain(kg, entity_set, claim_text, model, nlp):
    """Encuentra una cadena de hechos lógica usando búsqueda semántica."""
    if len(entity_set) < 3: return []
    for e1, e2, e3 in permutations(entity_set, 3):
        s1, r1, o1 = find_best_semantic_triple(kg, claim_text, [e1, e2], model, nlp)
        if s1:
            triple1 = (s1, r1, o1)
            s2, r2, o2 = find_best_semantic_triple(kg, claim_text, [e2, e3], model, nlp)
            if s2:
                triple2 = (s2, r2, o2)
                if e2 in {s1, o1} and e2 in {s2, o2}:
                    print(f"    - ¡Cadena de Hechos Semántica Encontrada!: {triple1} -> {triple2}")
                    return [triple1, triple2]
    print("    - No se pudo reconstruir una cadena de hechos semántica.")
    return []

# =====================================================================
# SECCIÓN 2: FUNCIONES DE BÚSQUEDA DE REEMPLAZO
# =====================================================================

def find_replacement_literals(kg, relation, cache):
    if relation in cache: return cache.get(relation, [])
    is_likely_literal = lambda o: not (get_entity_types(kg, o) or (isinstance(o, str) and o in kg))
    candidates = {obj for props in kg.values() if relation in props for obj in props[relation] if is_likely_literal(obj)}
    result = list(candidates)
    cache[relation] = result
    return result

def find_replacement_entities(kg, object_types, cache):
    if not object_types: return []
    cache_key = tuple(sorted(object_types))
    if cache_key in cache: return cache.get(cache_key, [])
    object_types_set = set(object_types)
    candidates = {e for e, props in kg.items() if 'type' in props and not object_types_set.isdisjoint(props['type'])}
    result = list(candidates)
    cache[cache_key] = result
    return result

def find_plausible_entity_replacements(kg, triple, cache):
    _, relation, _ = triple
    cache_key = f"plausible_{relation}"
    if cache_key in cache: return cache.get(cache_key, [])
    is_entity = lambda o: get_entity_types(kg, o) or (isinstance(o, str) and o in kg)
    plausible_candidates = {o_val for s_key in kg if relation in kg[s_key] for o_val in kg[s_key][relation] if is_entity(o_val)}
    result = list(plausible_candidates)
    cache[cache_key] = result
    return result

# =====================================================================
# SECCIÓN 3: FUNCIONES DE PERTURBACIÓN
# =====================================================================

def perturb_entity_object(kg, triple, cache, model):
    subject, relation, obj = triple
    print(f"    - Iniciando perturbación de entidad para: '{obj}'")
    valid_candidates = []
    
    object_types = get_entity_types(kg, obj)
    if object_types:
        print(f"    - DEBUG: El objeto '{obj}' tiene tipos: {object_types}. Buscando por similitud de tipo.")
        candidates_by_type = find_replacement_entities(kg, object_types, cache)
        valid_candidates = [c for c in candidates_by_type if c != obj and c != subject]

    if not valid_candidates:
        print(f"    - DEBUG: No se encontraron candidatos por tipo o el objeto no tenía tipos. Usando fallback de búsqueda semántica.")
        candidates_by_cooc = find_plausible_entity_replacements(kg, triple, cache)
        semantic_candidates = [c for c in candidates_by_cooc if c != obj and c != subject and isinstance(c, str)]
        if not semantic_candidates:
            print(f"  - Fallo en Perturbación: No se encontraron candidatos de co-ocurrencia para '{relation}'.")
            return None
            
        SAMPLE_SIZE = 1000
        sample = random.sample(semantic_candidates, min(len(semantic_candidates), SAMPLE_SIZE))
        
        try:
            obj_embedding = model.encode(obj.replace('_', ' '), convert_to_tensor=True)
            cand_embeddings = model.encode([c.replace('_', ' ') for c in sample], convert_to_tensor=True)
            top_hits = util.semantic_search(obj_embedding, cand_embeddings, top_k=min(10, len(sample)))[0]
            
            if not top_hits: raise IndexError
            
            replacement = sample[random.choice(top_hits)['corpus_id']]
            
            print(f"  - Perturbación (Entidad Semántica) Exitosa: Se reemplaza '{obj}' por el más similar '{replacement}'")
            return {'perturbed_triple': (subject, relation, replacement), 'perturbation_type': 'SEMANTIC_ENTITY_SUBSTITUTION'}
        except (IndexError, RuntimeError):
            print("  - Fallo en búsqueda semántica de entidad, usando co-ocurrencia aleatoria.")
            replacement = random.choice(semantic_candidates)
            return {'perturbed_triple': (subject, relation, replacement), 'perturbation_type': 'COOCURRENCE_ENTITY_SUBSTITUTION'}

    if valid_candidates:
        replacement = random.choice(valid_candidates)
        print(f"  - Perturbación (Entidad por Tipo) Exitosa: Se reemplaza '{obj}' por '{replacement}'")
        return {'perturbed_triple': (subject, relation, replacement), 'perturbation_type': 'TYPED_ENTITY_SUBSTITUTION'}
        
    print(f"  - Fallo Final en Perturbación de Entidad: No se encontraron candidatos.")
    return None

def perturb_literal_object_semantic(kg, triple, cache, model):
    subject, relation, obj = triple
    candidates = find_replacement_literals(kg, relation, cache)
    valid_candidates = [c for c in candidates if c != obj and isinstance(c, str) and c.strip() != '']
    
    if valid_candidates:
        SAMPLE_SIZE = 1000
        sample = random.sample(valid_candidates, min(len(valid_candidates), SAMPLE_SIZE))
        try:
            obj_embedding = model.encode(obj, convert_to_tensor=True)
            cand_embeddings = model.encode(sample, convert_to_tensor=True)
            top_hits = util.semantic_search(obj_embedding, cand_embeddings, top_k=min(5, len(sample)))[0]
            if not top_hits: raise IndexError
            replacement = sample[random.choice(top_hits)['corpus_id']]
            print(f"  - Perturbación (Literal Semántico) Exitosa: Se reemplaza '{obj}' por '{replacement}'")
            return {'perturbed_triple': (subject, relation, replacement), 'perturbation_type': 'SEMANTIC_LITERAL_SUBSTITUTION'}
        except (IndexError, RuntimeError):
            replacement = random.choice(valid_candidates)
            print(f"  - Perturbación (Literal Aleatorio) Exitosa: Se reemplaza '{obj}' por '{replacement}'")
            return {'perturbed_triple': (subject, relation, replacement), 'perturbation_type': 'RANDOM_LITERAL_SUBSTITUTION'}
    
    print(f"  - DEBUG: No se encontraron candidatos literales. Intentando fallback con entidades.")
    return perturb_entity_object(kg, triple, cache, model)

def perturb_negation(claim_text, triple):
    negation_words = ['not', 'no', 'never', "isn't", "wasn't", "aren't"]
    pattern = r'\b(' + '|'.join(negation_words) + r')\b'
    perturbed_claim = re.sub(pattern, '', claim_text, flags=re.IGNORECASE).strip().replace("  ", " ")
    if perturbed_claim != claim_text:
        return {'original_triple': triple, 'perturbed_claim': perturbed_claim, 'perturbation_type': 'NEGATION_REMOVAL'}
    return None

def regenerate_claim_with_llm(pipe, original_claim, original_triple, perturbed_triple):
    """
    Usa un LLM para reescribir un claim original para que refleje un nuevo hecho falso.
    """
    # Formatear los triples para que sean legibles en el prompt
    original_fact_str = f"• Subject: {original_triple[0]}\n    • Relation: {original_triple[1]}\n    • Object: {original_triple[2]}"
    false_fact_str = f"• Subject: {perturbed_triple[0]}\n    • Relation: {perturbed_triple[1]}\n    • Object: {perturbed_triple[2]}"

    system_prompt = '''
You are an assistant specialized in rewriting sentences to create test data.
Your task is to take an “Original Sentence” and rewrite it so that it reflects the information from the “False Fact”, while maintaining a style and tone similar to the original.
The “Original Fact” provides context.
'''

    user_prompt = f'''
Original Sentence:
{original_claim}

Original Fact (what was true):
{original_fact_str}

False Fact (what is now true):
{false_fact_str}

Rewrite the “Original Sentence” to incorporate the information from the “False Fact.” Respond only with the rewritten sentence.
'''

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": user_prompt}]}
    ]

    try:
        output = pipe(messages, max_new_tokens=200)
        rewritten_claim = output[0]["generated_text"][-1]["content"]
        
        rewritten_claim = rewritten_claim.split(":")[-1].strip().replace('"', '')
        
        print(f"  - Claim Regenerado por LLM: \"{rewritten_claim}\"")
        return rewritten_claim
        
    except Exception as e:
        print(f"  - ERROR: Fallo en la regeneración con LLM: {e}")
        return None
    
# =====================================================================
# SECCIÓN 4: BUCLE PRINCIPAL (MAIN)
# =====================================================================

def main():
    original_stdout = sys.stdout
    sys.stdout = Logger("log_proceso_perturbacion.txt")

    try:
        print("Cargando modelos...")
        semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
        nlp_model = spacy.load("en_core_web_sm")

        pipe = pipeline(
            "image-text-to-text",
            model="google/gemma-3-4b-it",
            device="cuda",
            torch_dtype=torch.bfloat16,
            token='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'
        )
        print("¡Modelos cargados!")

        KG_PATH = '/home/aarroyo/kg/Fact-or-Fiction/data/dbpedia/dbpedia_2015_undirected_light.pickle'
        CLAIMS_PATH = 'one_hop_claims.json'
        
        knowledge_graph = load_pickle(KG_PATH)
        one_hop_claims = load_json(CLAIMS_PATH)

        if not knowledge_graph or not one_hop_claims: return

        perturbed_cases, literal_cache, entity_cache = [], {}, {}
        
        print(f"\n--- INICIANDO PERTURBACIÓN DE {len(one_hop_claims)} CLAIMS ---")

        # i = 0
        for claim_text, claim_data in one_hop_claims.items():
            # i = i+1
            # if i >= 10:
                # break

            print(f"\n====================\nProcesando Claim: \"{claim_text}\"")
            claim_types = set(claim_data.get('types', []))
            
            perturbation_result, triple_original = None, None

            if 'multi claim' in claim_types:
                fact_chain = find_fact_chain(knowledge_graph, claim_data['Entity_set'], claim_text, semantic_model, nlp_model)
                if fact_chain:
                    triple_original = random.choice(fact_chain)
                    print(f"    - Se ha seleccionado el siguiente triple para perturbar: {triple_original}")
                    s, r, o = triple_original
                    
                    is_likely_literal = isinstance(o, str) and (o.isdigit() or o.startswith('"'))
                    object_types = get_entity_types(knowledge_graph, o)
                    
                    if (object_types or (isinstance(o, str) and o in knowledge_graph)) and not is_likely_literal:
                        perturbation_result = perturb_entity_object(knowledge_graph, triple_original, entity_cache, semantic_model)
                    else:
                        perturbation_result = perturb_literal_object_semantic(knowledge_graph, triple_original, literal_cache, semantic_model)

            elif 'negation' in claim_types:
                s, r, o = find_triple_from_entities_v2(knowledge_graph, claim_data['Entity_set'])
                if s:
                    triple_original = (s, r, o)
                    perturbation_result = perturb_negation(claim_text, triple_original)

            else: # One-hop claims
                s, r, o = (None, None, None)
                if len(claim_data['Entity_set']) >= 2:
                    s, r, o = find_best_semantic_triple(knowledge_graph, claim_text, claim_data['Entity_set'], semantic_model, nlp_model)
                elif len(claim_data['Entity_set']) == 1:
                    entity = claim_data['Entity_set'][0]
                    s, r, o = find_best_triple_for_single_entity(knowledge_graph, claim_text, entity, semantic_model, nlp_model)

                if s:
                    triple_original = (s, r, o)
                    print(f"  - Triple Relevante Seleccionado: {triple_original}")
                    
                    is_likely_literal = isinstance(o, str) and (o.isdigit() or (o.startswith('"') and o.endswith('"')))
                    object_types = get_entity_types(knowledge_graph, o)
                    
                    if (object_types or (isinstance(o, str) and o in knowledge_graph)) and not is_likely_literal:
                        print("    - DEBUG: El objeto del triple fue clasificado como ENTIDAD.")
                        perturbation_result = perturb_entity_object(knowledge_graph, triple_original, entity_cache, semantic_model)
                    else:
                        print("    - DEBUG: El objeto del triple fue clasificado como LITERAL.")
                        perturbation_result = perturb_literal_object_semantic(knowledge_graph, triple_original, literal_cache, semantic_model)

            if perturbation_result:
                # --- INICIO DE LA MODIFICACIÓN ---

                # 1. Obtener el triple perturbado
                perturbed_triple = perturbation_result.get('perturbed_triple')

                if perturbed_triple:
                    # 2. Llamar al LLM para regenerar el claim
                    perturbed_claim_llm = regenerate_claim_with_llm(
                        pipe,
                        claim_text, 
                        triple_original, 
                        perturbed_triple
                    )
                    
                    # 3. Guardar el resultado si el LLM tuvo éxito
                    if perturbed_claim_llm:
                        print("  => ÉXITO DE GENERACIÓN (LLM): Se guardará este caso.")
                        final_case = {
                            'original_claim': claim_text,
                            'original_triple': triple_original,
                            'perturbed_claim': perturbed_claim_llm, # Usamos el claim del LLM
                            'perturbation_type': perturbation_result.get('perturbation_type'),
                            'perturbed_triple': perturbed_triple
                        }
                        perturbed_cases.append(final_case)
                    else:
                        print("  => FALLO DE GENERACIÓN (LLM): El LLM no pudo reescribir el claim.")

                # Si la perturbación fue de otro tipo (ej. NEGATION_REMOVAL que genera el claim directamente)
                elif 'perturbed_claim' in perturbation_result:
                     print("  => ÉXITO DE GENERACIÓN (NEGATION): Se guardará este caso.")
                     final_case = {'original_claim': claim_text, 'original_triple': triple_original}
                     final_case.update(perturbation_result)
                     perturbed_cases.append(final_case)
            else:
                print("  => FALLO DE GENERACIÓN: No se pudo crear una perturbación válida.")

        print(f"\n--- PROCESO FINALIZADO ---")
        print(f"Claims procesados: {len(one_hop_claims)}. Casos generados: {len(perturbed_cases)}.")
        
        with open("perturbed_test_cases_final.json", "w") as f:
            json.dump(perturbed_cases, f, indent=4)
        print("\nResultados guardados en 'perturbed_test_cases_final.json'")

    finally:
        if isinstance(sys.stdout, Logger):
            sys.stdout.close()
        sys.stdout = original_stdout
        print("\nLog guardado en 'log_proceso_perturbacion.txt'")

if __name__ == "__main__":
    main()