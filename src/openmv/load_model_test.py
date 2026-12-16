import gc
import ml

gc.collect()
model = ml.Model("/flash/aguacate_ligero_openmv.tflite")

print("MODELO CARGADO")
print("Labels:", model.labels)
print("Input:", model.input_shape)
print("Output:", model.output_shape)
print("RAM:", model.ram)
