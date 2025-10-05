import json
import pickle
import sys
import pprint

# =====================================================================
# SECCIÓN 1: FUNCIONES DE AYUDA
# =====================================================================

def load_pickle(filepath):
    """Carga un archivo pickle."""
    print(f"Cargando archivo Pickle desde: {filepath}...")
    try:
        with open(filepath, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en la ruta: {filepath}")
        return None

def load_json(filepath):
    """Carga un archivo JSON."""
    print(f"Cargando archivo JSON desde: {filepath}...")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error al cargar {filepath}: {e}")
        return None

def get_single_step_subgraph(kg, entity_set):
    """Recupera la evidencia "single-step" para un conjunto de entidades."""
    subgraph = set()
    if entity_set is None:
        return []
    for entity in entity_set:
        if isinstance(entity, str) and entity in kg:
            for relation, objects in kg[entity].items():
                for obj in objects:
                    subgraph.add((entity, relation, obj))
    return [list(triple) for triple in subgraph]

# =====================================================================
# SECCIÓN 2: LÓGICA PRINCIPAL CON LA NUEVA FUNCIONALIDAD
# =====================================================================

def create_evaluation_dataset():
    """
    Función principal que crea un dataset de evaluación completo, incluyendo
    la evidencia tanto para el claim original como para el perturbado.
    """
    # --- 1. CONFIGURACIÓN DE RUTAS ---
    KG_PATH = '/home/aarroyo/kg/Fact-or-Fiction/data/dbpedia/dbpedia_2015_undirected_light.pickle'
    PERTURBED_DATA_PATH = 'perturbed_test_cases_final.json'
    ORIGINAL_DATA_PATH = 'one_hop_claims.json'
    OUTPUT_DATASET_PATH = 'evaluation_dataset_complete.json'
    
    # --- 2. CARGA DE RECURSOS ---
    knowledge_graph = load_pickle(KG_PATH)
    perturbed_cases = load_json(PERTURBED_DATA_PATH)
    original_factkg_data = load_json(ORIGINAL_DATA_PATH)

    if not knowledge_graph or not perturbed_cases or not original_factkg_data:
        print("No se pudieron cargar todos los archivos necesarios. Abortando.")
        return

    # Crear DOS mapas de búsqueda: uno para etiquetas y otro para entidades ---
    original_labels_map = {}
    original_entities_map = {}
    for claim, data in original_factkg_data.items():
        original_labels_map[claim] = "SUPPORTED" if data['Label'][0] else "REFUTED"
        original_entities_map[claim] = data['Entity_set']
    
    print(f"Creados mapas de búsqueda con {len(original_labels_map)} claims originales (etiquetas y entidades).")

    # --- 3. BUCLE DE CREACIÓN DEL DATASET ---
    print(f"\n--- INICIANDO LA CREACIÓN DEL DATASET CON {len(perturbed_cases)} CASOS PERTURBADOS ---")
    
    evaluation_dataset = []
    
    for i, case in enumerate(perturbed_cases):
        if (i + 1) % 100 == 0:
            print(f"Procesando caso {i+1}/{len(perturbed_cases)}...")

        original_claim = case['original_claim']
        original_label = original_labels_map.get(original_claim)

        if original_label != "SUPPORTED":
            continue
        
        # --- Generar evidencia para el claim ORIGINAL y el PERTURBADO ---
        
        # 2a. Evidencia para el claim ORIGINAL
        original_entity_set = original_entities_map.get(original_claim)
        original_evidence = get_single_step_subgraph(knowledge_graph, original_entity_set)

        # 2b. Evidencia para el claim PERTURBADO
        perturbed_claim = case['perturbed_claim'] 
        expected_perturbed_label = ""
        perturbed_entity_set = set()

        if case.get('perturbation_type') == 'NEGATION_REMOVAL':
            expected_perturbed_label = "SUPPORTED"
            s, _, o = case['original_triple']
            perturbed_entity_set = {s, o}
        else:
            expected_perturbed_label = "REFUTED"
            if 'perturbed_triple' in case and case['perturbed_triple']:
                 s, _, o = case['perturbed_triple']
                 perturbed_entity_set = {s, o}

        perturbed_evidence = get_single_step_subgraph(knowledge_graph, perturbed_entity_set)
        
        # --- Guardar AMBAS evidencias en el punto de dato final ---
        final_data_point = {
            "original_claim": original_claim,
            "original_label": original_label,
            "original_evidence": original_evidence, # <-- EVIDENCIA ORIGINAL
            "perturbed_claim": perturbed_claim,
            "perturbed_label": expected_perturbed_label,
            "perturbed_evidence": perturbed_evidence, # <-- EVIDENCIA PERTURBADA
            "metadata": {
                "perturbation_type": case.get('perturbation_type'),
                "original_triple": case.get('original_triple'),
                "perturbed_triple": case.get('perturbed_triple')
            }
        }
        
        evaluation_dataset.append(final_data_point)

    # --- 4. GUARDAR EL DATASET FINAL
    print("\n--- PROCESO FINALIZADO ---")
    print(f"Se generaron {len(evaluation_dataset)} casos de prueba para la evaluación.")
    
    with open(OUTPUT_DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_dataset, f, indent=4, ensure_ascii=False)
        
    print(f"Dataset de evaluación completo guardado en: '{OUTPUT_DATASET_PATH}'")
    
    if evaluation_dataset:
        print("\n--- Ejemplo de un caso de prueba generado (nueva estructura): ---")
        example = evaluation_dataset[0] if evaluation_dataset else None
        if example:
            pprint.pprint(example)


if __name__ == "__main__":
    create_evaluation_dataset()