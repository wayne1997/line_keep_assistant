# src/overlay.py

import csv
import os


class CSVWriter:
    def __init__(self, filename, output_dir="../outputs"):
        os.makedirs(output_dir, exist_ok=True)
        self.filepath = os.path.join(output_dir, filename)

        # Definición de la cabecera del archivo
        self.header = [
            'frame_id',
            'left_detected',
            'right_detected',
            'left_conf',
            'right_conf',
            'lat_offset_m'
        ]

        # Abrir el archivo y escribir la cabecera
        try:
            self.file = open('/Users/ander/Developer/Master/SensorVehicles/line_keep_assistant/outputs/per_frame.csv', 'w', newline='')
            self.writer = csv.writer(self.file)
            self.writer.writerow(self.header)
            self.frame_id = 0
            print(f"✅ CSV Writer initialized: {self.filepath}")
        except Exception as e:
            print(f"❌ Error opening CSV: {e}")
            self.file = None

    def write_row(self, left_detected, right_detected, left_conf, right_conf, lat_offset_m):
        """Escribe una fila de datos para el frame actual."""
        if self.file:
            try:
                row = [
                    self.frame_id,
                    int(left_detected),
                    int(right_detected),
                    round(left_conf, 4),
                    round(right_conf, 4),
                    round(lat_offset_m, 4)
                ]
                self.writer.writerow(row)
                self.frame_id += 1
            except Exception as e:
                # Si algún dato no es convertible (ej: un NaN), captura el error
                print(f"⚠️ Error de escritura de fila en frame {self.frame_id}: {e}")
                self.frame_id += 1  # Incrementar para continuar

    def close(self):
        if self.file:
            self.file.close()
            print("✅ CSV cerrado.")