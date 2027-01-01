# Lector UOS

Desde la raíz de esta carpeta, compila y valida en una línea:

```sh
GO111MODULE=off go build -o lector-bin ./lector && ./lector-bin validar casos/c01.uos
```

Para leer los valores solicitados:

```sh
./lector-bin leer casos/c01.uos
```

`validar` emite JSON con `verdict`, `findings`, `distributable` y el recuento `external_count` del check 6. `leer` emite `centro_mm`, `gris_field`, `gris_field_fit` y `color_diente_44`; devuelve `null` cuando falta el dato o no está declarado cómo interpretarlo. El código usa únicamente la biblioteca estándar de Go.
