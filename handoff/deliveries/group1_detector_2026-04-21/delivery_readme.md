# delivery readme

## scope
This package contains the group1 detector closure artifacts only.

## included
- frozen detector baseline
- official val evidence
- strict compare evidence
- detector entry audit
- conf030 predict pack
- orchard regression manifest
- detector schema
- sample detection json
- pt speed smoke
- snapshot manifest and hashes

## not included as mainline scope
- reid
- tracking runtime
- ros bridge
- vehicle-side integration
- deep deployment optimization

## default rule
All detector actions must explicitly use the latest model absolute path, not CURRENT_MAINLINE_MODEL.
