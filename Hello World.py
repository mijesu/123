print ("Hello World , 123")

print ("7890")

print ("ABCD")

print ("IJKL")


arr = [[i * 9 + j + 1 for j in range(9)] for i in range(9)]
for row in arr:
    print(" ".join(f"{n:2}" for n in row))
