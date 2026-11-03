#Mapeo oficial y resolución de pueblos mágicos
import pandas as pd

# Mapeo manual verificado de los 40 pueblos a nombres oficiales con acentos
OFFICIAL_TOWN_NAMES = {
    "Ajijic": "Ajijic",
    "Atlixco": "Atlixco",
    "Bacalar": "Bacalar",
    "Bernal": "Bernal",
    "Chiapa_de_Corzo": "Chiapa de Corzo",
    "Cholula": "Cholula",
    "Coatepec": "Coatepec",
    "Creel": "Creel",
    "Cuatro_Cienegas": "Cuatro Ciénegas",
    "Cuetzalan": "Cuetzalan",
    "Dolores_Hidalgo": "Dolores Hidalgo",
    "Huasca_de_Ocampo": "Huasca de Ocampo",
    "Isla_Mujeres": "Isla Mujeres",
    "Ixtapan_de_la_Sal": "Ixtapan de la Sal",
    "Izamal": "Izamal",
    "Loreto": "Loreto",
    "Malinalco": "Malinalco",
    "Mazunte": "Mazunte",
    "Metepec": "Metepec",
    "Orizaba": "Orizaba",
    "Palenque": "Palenque",
    "Parras": "Parras de la Fuente",
    "Patzcuaro": "Pátzcuaro",
    "Real_de_Catorce": "Real de Catorce",
    "San_Cristobal_de_las_Casas": "San Cristóbal de las Casas",
    "Sayulita": "Sayulita",
    "Tapalpa": "Tapalpa",
    "Taxco": "Taxco",
    "Teotihuacan": "Teotihuacán",
    "Tepotzotlan": "Tepotzotlán",
    "Tepoztlan": "Tepoztlán",
    "Tequila": "Tequila",
    "Tequisquiapan": "Tequisquiapan",
    "Tlaquepaque": "Tlaquepaque",
    "TodosSantos": "Todos Santos",
    "Tulum": "Tulum",
    "Valladolid": "Valladolid",
    "Valle_de_Bravo": "Valle de Bravo",
    "Xilitla": "Xilitla",
    "Zacatlan": "Zacatlán",
}

# Mapeo de regiones a nombres legibles en español con acentos oficiales
REGION_MAP_ES = {
    "Baja_CaliforniaSur": "Baja California Sur",
    "Chiapas": "Chiapas",
    "Chihuahua": "Chihuahua",
    "Coahuila": "Coahuila",
    "Estado_de_Mexico": "Estado de México",
    "Guanajuato": "Guanajuato",
    "Guerrero": "Guerrero",
    "Hidalgo": "Hidalgo",
    "Jalisco": "Jalisco",
    "Michoacan": "Michoacán",
    "Morelos": "Morelos",
    "Nayarit": "Nayarit",
    "Oaxaca": "Oaxaca",
    "Puebla": "Puebla",
    "Queretaro": "Querétaro",
    "QuintanaRoo": "Quintana Roo",
    "San_Luis_Potosi": "San Luis Potosí",
    "Veracruz": "Veracruz",
    "Yucatan": "Yucatán",
}


# Catálogo oficial exhaustivo de asignación de región/estado para los 40 Pueblos Mágicos
OFFICIAL_TOWN_REGIONS = {
    "Ajijic": "Jalisco",
    "Atlixco": "Puebla",
    "Bacalar": "QuintanaRoo",
    "Bernal": "Queretaro",
    "Chiapa_de_Corzo": "Chiapas",
    "Cholula": "Puebla",
    "Coatepec": "Veracruz",
    "Creel": "Chihuahua",
    "Cuatro_Cienegas": "Coahuila",
    "Cuetzalan": "Puebla",
    "Dolores_Hidalgo": "Guanajuato",
    "Huasca_de_Ocampo": "Hidalgo",
    "Isla_Mujeres": "QuintanaRoo",
    "Ixtapan_de_la_Sal": "Estado_de_Mexico",
    "Izamal": "Yucatan",
    "Loreto": "Baja_CaliforniaSur",
    "Malinalco": "Estado_de_Mexico",
    "Mazunte": "Oaxaca",
    "Metepec": "Estado_de_Mexico",
    "Orizaba": "Veracruz",
    "Palenque": "Chiapas",
    "Parras": "Coahuila",
    "Patzcuaro": "Michoacan",
    "Real_de_Catorce": "San_Luis_Potosi",
    "San_Cristobal_de_las_Casas": "Chiapas",
    "Sayulita": "Nayarit",
    "Tapalpa": "Jalisco",
    "Taxco": "Guerrero",
    "Teotihuacan": "Estado_de_Mexico",
    "Tepotzotlan": "Estado_de_Mexico",
    "Tepoztlan": "Morelos",
    "Tequila": "Jalisco",
    "Tequisquiapan": "Queretaro",
    "Tlaquepaque": "Jalisco",
    "TodosSantos": "Baja_CaliforniaSur",
    "Tulum": "QuintanaRoo",
    "Valladolid": "Yucatan",
    "Valle_de_Bravo": "Estado_de_Mexico",
    "Xilitla": "San_Luis_Potosi",
    "Zacatlan": "Puebla",
}


def build_town_map(df: pd.DataFrame) -> pd.DataFrame:
    # Agrupa pueblos sobre los registros 'kept' y valida que existan los 40
    records = []
    grouped = df.groupby("Town")

    for town_id, group in grouped:
        n_docs = len(group)
        town_id_str = str(town_id)
        town_name = OFFICIAL_TOWN_NAMES.get(town_id_str)
        if not town_name:
            raise ValueError(f"Pueblo no mapeado: '{town_id_str}'")

        expected_region = OFFICIAL_TOWN_REGIONS.get(town_id_str)
        if not expected_region:
            raise ValueError(f"Región oficial no mapeada para el pueblo: '{town_id_str}'")

        reg_counts = group["Region"].value_counts()
        is_ambiguous = len(reg_counts) > 1 or (not reg_counts.empty and str(reg_counts.index[0]) != expected_region)
        top_region = expected_region
        region_name = REGION_MAP_ES.get(top_region, top_region)
        records.append(
            {
                "town_id": town_id_str,
                "town_name": town_name,
                "region": top_region,
                "region_name": region_name,
                "n_docs": int(n_docs),
                "region_ambiguous": bool(is_ambiguous),
            }
        )

    df_map = pd.DataFrame(records).sort_values("town_id").reset_index(drop=True)
    if len(df_map) != 40:
        raise ValueError(
            f"Se esperaban exactamente 40 pueblos, encontrados: {len(df_map)}"
        )

    return df_map
