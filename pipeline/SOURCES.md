# Sources of the cooking model and the search index

`model.joblib` and `product_search.ndjson.gz` hold nutrition values that come from the public food
composition tables below. Pocket Nutrition modified them: it selected the rows, combined those that
describe the same food, converted the units and conventions, and computed cooked values from them.
Some values are still identical to those of a table.

Keep this file with any copy of the data. None of these organisations endorses Pocket Nutrition.

## Food composition tables

| Table | Credit | Terms |
| --- | --- | --- |
| Ciqual 2025, France | Anses, [Ciqual French food composition table](https://ciqual.anses.fr/) | [Licence Ouverte / Open Licence](https://www.etalab.gouv.fr/licence-ouverte-open-licence/) |
| McCance and Widdowson, United Kingdom | [McCance and Widdowson's Composition of Foods Integrated Dataset](https://www.gov.uk/government/publications/composition-of-foods-integrated-dataset-cofid) 2021. Contains public sector information licensed under the Open Government Licence v3.0. | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| FoodData Central, United States: Foundation Foods and SR Legacy | U.S. Department of Agriculture, Agricultural Research Service, [FoodData Central](https://fdc.nal.usda.gov/) | Public domain |
| BLS 4.0, Germany | Max Rubner-Institut (2025): Bundeslebensmittelschlüssel (BLS), Version 4.0 — Deutsche Nährstoffdatenbank. Karlsruhe. DOI: [10.25826/Data20251217-134202-0](https://doi.org/10.25826/Data20251217-134202-0) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

### National tables from EFSA

These seven tables were read from the European Food Safety Authority's
[EU Food Composition Database](https://www.efsa.europa.eu/en/microstrategy/food-composition-data-2026),
2026. EFSA is acknowledged as the source, and each table stays under the terms of its provider.

| Table | Provider | Terms |
| --- | --- | --- |
| NEVO 2025, Netherlands | RIVM, [Dutch food composition database](https://nevo-online.rivm.nl/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Matvaretabellen 2026, Norway | Norwegian Food Safety Authority, [Norwegian Food Composition Database](https://www.matvaretabellen.no/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Food database, version 2025-10-29, Sweden | [Swedish Food Agency](https://www.livsmedelsverket.se/) (Livsmedelsverket) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Frida 5.4, Denmark | DTU National Food Institute, [Frida](https://frida.fooddata.dk/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Fineli 2025, Finland | Finnish Institute for Health and Welfare, [Fineli](https://fineli.fi/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| ÍSGEM 5.0, Iceland | [Matís](https://www.matis.is/), Icelandic Food Composition Database | Publication allowed if the source is cited |
| CREA 2024, Italy | CREA Alimenti e Nutrizione, [Italian Food Composition Database](https://www.alimentinutrizione.it/) | Reproduction allowed if the source is cited |

The energy of the Danish foods comes from a later version, loaded separately: Poulsen, Anders;
Langwagen, Marija; Jakobsen, Jette (2026). *The Danish Food Composition Database, version 6.1*.
Technical University of Denmark. Dataset. DOI:
[10.11583/DTU.32312844](https://doi.org/10.11583/DTU.32312844).
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Weight changes during cooking

- Food Standards Australia New Zealand, Nutrition Panel Calculator 2026, weight change factors.
  © Commonwealth of Australia and [Food Standards Australia New Zealand](https://www.foodstandards.gov.au/).
  Adapted under the terms of use of the calculator.
- U.S. Department of Agriculture, Table of Cooking Yields for Meat and Poultry, Release 2. Public
  domain.
- Matthews, R. H. and Garrison, Y. J. (1975). Food Yields Summarized by Different Stages of
  Preparation. Agriculture Handbook No. 102, USDA Agricultural Research Service. Public domain.
- Swedish Food Agency, yield factors of the recipes of its food database, credited above. CC BY 4.0.

## Names, portions and links between foods

[pocket-nutrition/knowledge](https://github.com/pocket-nutrition/knowledge), the Food Dataset of
Pocket Nutrition, under the licence of that repository.

No value comes from Open Food Facts.
