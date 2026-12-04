import moabb.datasets as ds

names = ["Pan2025", "Weibo2014", "Leeuwis2021",
         "Dreyer2023", "PhysionetMI", "Tavakolan2017"]
for name in names:
    try:
        d = getattr(ds, name)()
        print(name, "subjects:", len(d.subject_list))
    except Exception as e:
        print(name, "NOT AVAILABLE:", type(e).__name__)