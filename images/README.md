# Real-image validation inputs

The 10 images used by `python/validate_images.py` come from Wikimedia Commons.
They are fetched by `python python/fetch_images.py` (licence and author are read from
the Commons API and compared with the CSV; each file is checked against its pinned sha256; anything not CC0 / public domain / CC BY is rejected). The `.jpg` files
are git-ignored; `SOURCES.csv` (header `filename,source_url,author,license,sha256`) is tracked
and is required by the validation script, which refuses to run if any field is empty.
The files are Commons renderings at most 1280 px wide (the original if smaller).
Licences require attribution for CC BY; no changes beyond downscaling were made.

| file | author | licence | source |
|---|---|---|---|
| golden_retriever.jpg | MichaelMcPhee | CC BY 3.0 | <https://commons.wikimedia.org/wiki/File:Callie_the_golden_retriever_puppy.jpg> |
| zebra.jpg | HasselbladWhisperer | CC0 | <https://commons.wikimedia.org/wiki/File:Masai_Mara_Zebra.jpg> |
| lighthouse.jpg | JensKunstfreund | CC BY 4.0 | <https://commons.wikimedia.org/wiki/File:Der_Leuchtturm_von_Tr%C3%A9zien_im_August_2025_01.jpg> |
| steam_locomotive.jpg | Warikowit | CC BY 4.0 | <https://commons.wikimedia.org/wiki/File:Krauss_2-4-0_steam_locomotive_at_Thachalom_Railway_Museum.jpg> |
| strawberries.jpg | Sergei Gatitulin | CC BY 3.0 | <https://commons.wikimedia.org/wiki/File:A_Bowl_Of_Strawberries_(63753985).jpeg> |
| giraffe.jpg | George Baker | CC BY 4.0 | <https://commons.wikimedia.org/wiki/File:Giraffa_giraffa_angolensis_247334327.jpg> |
| banana.jpg | Sandra Fauconnier | CC0 | <https://commons.wikimedia.org/wiki/File:Banana_-_Q503.jpg> |
| bicycles.jpg | Mikołaj Wośko | CC BY 3.0 | <https://commons.wikimedia.org/wiki/File:Bikes_(206845431).jpeg> |
| espresso_cup.jpg | Shixart1985 | CC BY 2.0 | <https://commons.wikimedia.org/wiki/File:Coffee_cup_in_hands_at_a_cafe_during_a_morning_break_with_a_focus_on_espresso_served_on_a_small_plate.jpg> |
| mount_fuji.jpg | lumoplank | CC0 | <https://commons.wikimedia.org/wiki/File:Fuji,_assorted_-_FujiAssorted6854.jpg> |

Other sources may be used by replacing the files and `SOURCES.csv` (exactly 10 rows, all fields filled).
