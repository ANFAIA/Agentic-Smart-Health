package main

import _ "embed"

// manifestContractSchema is the accepted UOS 0.4 contract. The distributed
// schema is checked separately so a schema-only drift remains a warning.
//
//go:embed manifest-contract.json
var manifestContractSchema []byte
