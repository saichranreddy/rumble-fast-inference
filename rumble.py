from safetensors import safe_open

f = safe_open("/home/riftuser/r8/rumble/model.safetensors", "pt")
names = list(f.keys())
print(len(names), "tensors")


