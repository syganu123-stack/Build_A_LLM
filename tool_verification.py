print("1.", max(9.11, 9.9))
print("2.", "strawberry".count("r"))
print("3.", "Ubiquitous"[::3])

assert max(9.11, 9.9) == 9.9
assert "strawberry".count("r") == 3
assert "Ubiquitous"[::3] == "Uqts"

print("ALL THREE ANSWERS: PASS")
