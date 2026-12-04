from nlp_prescription_parser import parse_prescription_text_into_structured_items

text = """
SAICLINIC
Dr.Y.Lavanya
MBBS
Regd No.:96510
Near Ambedkar Staue,Miyapur
Dr.K.Chanakya Chandra Kumar
Hyderabad
MBBS
Regd No.68237
Tet
Date202
Name
MoPhone No.
Age/Gender
Ahos
Address
R
K/c/o-Hayputawion etuypstyp'
c/Feve in 3 day
14090
BR-
Dial Hanlo smy-ody
pR
ra.Aatsmp-3oday
CUE
pos myTn
ECG
20
V
964
"""

res = parse_prescription_text_into_structured_items(text)
print("Items count:", len(res["items"]))
for it in res["items"]:
    print("-->", it["medicine_name"], "|", it["standardized_candidate"], "|", it["form"], "|", it["strength"], "|", it["frequency"], "|", it["duration"])
