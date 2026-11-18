import pandas as pd
import questionary
from metrics import alpha_cronbach, alpha_krippendorff

def menu(df):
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
        nombre = questionary.text(message="Ingrese el nombre del evaluador").ask()
        queries = df["query"].tolist()
        salidas_esperadas = df["expected_concepts"].tolist()
        check = questionary.select(
            message="que tan importante fue esta recuperacion?",
            choices=["1", "2", "3", "4", "5"]
        )
        juicio = []

        for i in range(len(queries)):
            print(queries[i])
            print(salidas_esperadas[i])
            juicio.append(int(check.ask()))

        df[nombre] = juicio
        df.to_csv(file_path)
        menu(df)
    elif answer == "2. Ver columnas":
        columns = df.columns.tolist()
        print(columns)
        menu(df)

    elif answer == "3. Calcular metricas":
        no_evaluadores = ["query", "expected_concepts", "get_concepts", "query_id", "intent"]
        iterables = [i for i in df.columns if i not in no_evaluadores]
        evaluadores = []
        for i in iterables:
            evaluadores.append(df[i].tolist())

        alpha_k = alpha_krippendorff(evaluadores)
        alpha_c = alpha_cronbach(evaluadores)

        questionary.print(f"Alpha de Kripendorf {alpha_k}")
        questionary.print(f"Alpha de Cronbach {alpha_c}")
        menu(df)

    elif answer == "4. Salir":
        exit()

if __name__ == "__main__":
    file_path = questionary.path(message="Cual es la direccion del archivo?").ask()
    df = pd.read_csv(file_path)
    menu(df)







