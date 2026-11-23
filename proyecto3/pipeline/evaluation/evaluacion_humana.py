import pandas as pd
import questionary
import os
import numpy as np
from metrics import alpha_cronbach, alpha_krippendorff, dcg_at_k, ndcg_at_k, spearman_corr

def calcular_metricas_retrieval(df):
    no_evaluadores = [
        "Unnamed: 0",
        "query_id",
        "query",
        "intent",
        "expected_concepts",
        "relevance_score",
        "retrieval_result",
        "notes"
    ]
    columns = df.columns.tolist()
    evaluador_cols = [c for c in columns if c not in no_evaluadores]
    
    if len(evaluador_cols) < 2:
        print("Se necesitan al menos 2 evaluadores para calcular métricas.")
        return
    
    print(f"\nEvaluadores encontrados: {evaluador_cols}")
    print(f"{'=' * 60}\n")
    
    # Métricas por query
    dcg_scores = []
    ndcg_scores = []
    precision_scores = []
    
    for idx, row in df.iterrows():
        # Las calificaciones de los evaluadores para esta query son las "relevancias"
        relevances = [float(row[col]) for col in evaluador_cols if pd.notna(row[col])]

        
        if len(relevances) == 0:
            continue
        
        # DCG@K
        dcg = dcg_at_k(relevances, k=5)
        dcg_scores.append(dcg)
        
        # NDCG@K
        ndcg = ndcg_at_k(relevances, k=5)
        ndcg_scores.append(ndcg)
        
        # Precisión@K: proporción de calificaciones >= 3 (relevante) en top K
        k = min(5, len(relevances))
        relevant_count = sum(1 for r in relevances[:k] if r >= 3)
        precision = relevant_count / k
        precision_scores.append(precision)


    
    # Promedios generales
    mean_dcg = float(np.mean(dcg_scores)) if dcg_scores else 0.0
    mean_ndcg = float(np.mean(ndcg_scores)) if ndcg_scores else 0.0
    mean_precision = float(np.mean(precision_scores)) if precision_scores else 0.0
    
    # Alpha de Krippendorff y Cronbach
    evaluadores_data = [df[col].tolist() for col in evaluador_cols]
    alpha_k = alpha_krippendorff(evaluadores_data)
    alpha_c = alpha_cronbach(evaluadores_data)
    aux = {evaluador: df[evaluador] for evaluador in evaluador_cols}

    spearman = spearman_corr(aux)
    
    # Imprimir resultados
    questionary.print(f"{'=' * 60}")
    questionary.print(f"  METRICAS DE RETRIEVAL")
    questionary.print(f"{'=' * 60}")
    questionary.print(f"")
    questionary.print(f"  DCG@5  (Discounted Cumulative Gain):  {mean_dcg:.4f}")
    questionary.print(f"  NDCG@5 (Normalized DCG):              {mean_ndcg:.4f}")
    questionary.print(f"  Precisión@5 (relevancia >= 3):        {mean_precision:.4f}")
    questionary.print(f"")
    questionary.print(f"{'=' * 60}")
    questionary.print(f"  METRICAS DE CONFIABILIDAD INTER-EVALUADORES")
    questionary.print(f"{'=' * 60}")
    questionary.print(f"")
    questionary.print(f"  Alpha de Krippendorff (ordinal):       {alpha_k:.4f}")
    questionary.print(f"  Alpha de Cronbach:                     {alpha_c:.4f}")
    questionary.print(f"")
    questionary.print(f"{'=' * 60}")
    questionary.print(f"  RESUMEN POR EVALUADOR")
    questionary.print(f"{'=' * 60}")
    questionary.print(f"")
    questionary.print(str(spearman))
    
    for col in evaluador_cols:
        vals = df[col].dropna()
        media = vals.mean()
        std = vals.std()
        min_v = vals.min()
        max_v = vals.max()
        questionary.print(f"  {col:15s}  media={media:.2f}  std={std:.2f}  min={min_v}  max={max_v}")
    
    questionary.print(f"")
    questionary.print(f"{'=' * 60}\n")

def menu(df, file_path=None):
    question = questionary.select(
        message="Que es lo que quieres hacer?",
        choices=[
            "1. Agregar juicio humano",
            "2. Ver columnas",
            "3. Calcular metricas",
            "4. Salir"
        ]
    )

    answer = question.ask()


    if answer == "1. Agregar juicio humano":
        if file_path is None:
            print("Error: se necesita la ruta del archivo para guardar.")
            menu(df, file_path)
            return
        nombre = questionary.text(message="Ingrese el nombre del evaluador").ask()
        queries = df["query"].tolist()
        salidas_esperadas = df["retrieval_result"].tolist()
        check = questionary.select(
            message="que tan importante fue esta recuperacion?",
            choices=["1", "2", "3", "4", "5"]
        )
        juicio = []

        def imprimir_resultado_legible(resultado_texto):
            if not resultado_texto or pd.isna(resultado_texto):
                print("  (sin resultados)")
                return

            # Separar los resultados por " | "
            partes = resultado_texto.split(" | ")
            for parte in partes:
                parte = parte.strip()
                if parte:
                    print(parte)

        for i in range(len(queries)):
            print(f"Query: {queries[i]}")
            print("Resultados recuperados:")
            imprimir_resultado_legible(salidas_esperadas[i])
            print(f"{'=' * 60}")
            juicio.append(int(check.ask()))



        df[nombre] = juicio
        df.to_csv(file_path, index=False)
        menu(df, file_path)
    elif answer == "2. Ver columnas":
        columns = df.columns.tolist()
        print(columns)
        menu(df, file_path)
    elif answer == "3. Calcular metricas":
        calcular_metricas_retrieval(df)
        menu(df, file_path)

    elif answer == "4. Salir":
        exit()

if __name__ == "__main__":
    default_path = os.path.join(os.path.dirname(__file__), "retrieval_evaluation_ml04.csv")
    file_path = questionary.path(message="Cual es la direccion del archivo? (Enter para usar default)").ask() or default_path
    df = pd.read_csv(file_path)

    menu(df, file_path)







