import sqlite3
import csv

# Función para convertir el CSV a SQLite
def csv_to_sqlite(csv_file, sqlite_db):
    # Conexión a la base de datos SQLite
    conn = sqlite3.connect(sqlite_db)
    cursor = conn.cursor()

    # Leer el archivo CSV
    with open(csv_file, 'r', newline='', encoding='utf-8') as file:
        csv_reader = csv.reader(file)
        headers = next(csv_reader)  # Obtener los encabezados (primer fila del CSV)
        
        # Crear la tabla en SQLite con los encabezados del CSV como columnas
        columns = ', '.join([f'"{header}" REAL' for header in headers])  # Usamos REAL para valores decimales
        create_table_query = f"CREATE TABLE IF NOT EXISTS data ({columns});"
        cursor.execute(create_table_query)

        # Insertar los datos del CSV en la tabla
        for row in csv_reader:
            placeholders = ', '.join(['?'] * len(row))  # Generar los placeholders para los datos
            insert_query = f"INSERT INTO data ({', '.join(headers)}) VALUES ({placeholders})"
            cursor.execute(insert_query, row)
        
        # Guardar los cambios y cerrar la conexión
        conn.commit()
    conn.close()

# Uso del script
csv_file = 'datos_filtrados.csv'  # Nombre del archivo CSV
sqlite_db = 'midataset.sqlite'  # Nombre del archivo SQLite

csv_to_sqlite(csv_file, sqlite_db)
print(f"Los datos del archivo {csv_file} han sido importados a {sqlite_db}.")
