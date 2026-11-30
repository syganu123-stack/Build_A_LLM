from decimal import Decimal as D

units = 1247
sold = int(D(units) * D("0.83"))
returned = int(D(sold) * D("0.07"))
net_sold = sold - returned
unsold = units - sold

price = D("64.90") * D("0.88")

revenue = (
    net_sold * price
    + unsold * D("21.40")
)

costs = (
    units * D("38.75")
    + units * D("2.85")
    + D("6730")
)

profit = revenue - costs

print("Units sold:", sold)
print("Units returned:", returned)
print("Net units sold:", net_sold)
print("Unsold units:", unsold)
print("Discounted price:", price)
print("Total revenue:", revenue)
print("Total costs:", costs)
print("Unrounded profit:", profit)
print("Final profit:", profit.quantize(D("0.01")))

assert profit.quantize(D("0.01")) == D("930.46")

print("PROFIT VERIFICATION: PASS")
