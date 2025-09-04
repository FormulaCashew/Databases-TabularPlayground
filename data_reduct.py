import csv

# Función para filtrar y guardar el nuevo CSV con solo las columnas deseadas
def filter_csv_columns(input_csv, output_csv, selected_columns):
    with open(input_csv, 'r', newline='', encoding='utf-8') as infile:
        csv_reader = csv.DictReader(infile)  # Usamos DictReader para manejar las columnas por nombre
        with open(output_csv, 'w', newline='', encoding='utf-8') as outfile:
            # Escribimos los encabezados del CSV con las columnas seleccionadas
            csv_writer = csv.DictWriter(outfile, fieldnames=selected_columns)
            csv_writer.writeheader()
            
            # Filtramos y escribimos las filas
            for row in csv_reader:
                filtered_row = {col: row[col] for col in selected_columns}
                csv_writer.writerow(filtered_row)

# Uso del script
input_csv = 'TabularPlayground.csv'  # Nombre del archivo CSV original
output_csv = 'datos_filtrados.csv'  # Nombre del archivo CSV de salida
selected_columns = ['F_1_0', 'F_1_1', 'F_1_2', 'F_1_3', 'F_1_4', 'F_1_5']  # Columnas deseadas

filter_csv_columns(input_csv, output_csv, selected_columns)
print(f"El archivo filtrado ha sido guardado como {output_csv}.")
