from datetime import date
from typing import Any

from django import forms

from .ml_services import config_por_tipo, tipos_disponibles

RANGOS_SORTEO: dict[str, dict[str, Any]] = {
    "primitiva": {
        "max_bola": 49,
        "especiales": {"Complementario": (1, 49), "Reintegro": (0, 9)},
    },
    "euromillones": {
        "max_bola": 50,
        "especiales": {"Estrella1": (1, 12), "Estrella2": (1, 12)},
    },
    "gordo": {
        "max_bola": 54,
        "especiales": {"Clave": (0, 9)},
    },
}


class SorteoForm(forms.Form):
    """
    Formulario base para la inserción de un sorteo.
    Define los campos fijos y carga dinámicamente las opciones de tipos de sorteos disponibles.
    """
    tipo_sorteo = forms.ChoiceField(
        choices=[],
        label="Tipo de sorteo",
        widget=forms.Select(
            attrs={
                "class": "w-full rounded border border-gray-300 px-3 py-2 bg-white text-gray-800 focus:border-primary-500 focus:outline-none focus:ring-1 focus:ring-primary-500",
            }
        ),
    )
    fecha = forms.DateField(
        label="Fecha del sorteo",
        initial=date.today,
        input_formats=["%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%Y-%m-%d"],
        widget=forms.DateInput(
            format="%d/%m/%Y",
            attrs={
                "class": "w-full rounded border border-gray-300 px-3 py-2 text-gray-800 bg-white datepicker-input focus:border-primary-500 focus:outline-none focus:ring-1 focus:ring-primary-500",
                "placeholder": "dd/mm/aaaa",
                "autocomplete": "off",
            },
        ),
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Constructor del formulario. Carga de manera dinámica los tipos de sorteo activos.

        Args:
            *args: Argumentos posicionales para el inicializador de Django forms.
            **kwargs: Argumentos por nombre (p. ej. initial, data) para el inicializador de Django.
        """
        super().__init__(*args, **kwargs)
        self.fields["tipo_sorteo"].choices = [
            (t, t.capitalize()) for t in tipos_disponibles()
        ]

    def clean(self) -> dict[str, Any]:
        """
        Valida que los números de bolas principales y especiales estén dentro de rangos coherentes
        y que las bolas principales no estén repetidas.

        Returns:
            dict[str, Any]: Diccionario con los datos saneados y validados.
        """
        cleaned = super().clean()
        tipo = cleaned.get("tipo_sorteo")
        if tipo:
            cfg = config_por_tipo(tipo)
            num_bolas = len(cfg["numeros"])
            num_especiales = len(cfg["numeros_especiales"])
            bolas_vistas: dict[int, str] = {}
            for i in range(1, num_bolas + 1):
                field_name = f"bola_{i}"
                val = self.cleaned_data.get(field_name)
                if val is None or val < 1:
                    self.add_error(
                        field_name,
                        f"La bola {i} debe ser un número >= 1.",
                    )
                elif val in bolas_vistas:
                    self.add_error(
                        field_name,
                        f"El número {val} está repetido.",
                    )
                else:
                    bolas_vistas[val] = field_name
            for i in range(1, num_especiales + 1):
                field_name = f"especial_{i}"
                val = self.cleaned_data.get(field_name)
                if val is None or val < 0:
                    self.add_error(
                        field_name,
                        f"El especial {i} debe ser un número >= 0.",
                    )
        return cleaned


def construir_formulario_sorteo(tipo: str) -> type[forms.Form]:
    """
    Función factoría que construye dinámicamente una subclase de SorteoForm
    configurada con el número de bolas y números especiales correspondientes al tipo de sorteo.

    Args:
        tipo (str): Identificador del tipo de sorteo (p. ej. 'primitiva', 'gordo').

    Returns:
        type[forms.Form]: Clase del formulario adaptada dinámicamente con los campos correspondientes.
    """
    cfg = config_por_tipo(tipo)
    rango = RANGOS_SORTEO.get(tipo, {})
    max_bola = rango.get("max_bola")
    rangos_especiales = rango.get("especiales", {})

    num_bolas = len(cfg["numeros"])
    num_especiales = len(cfg["numeros_especiales"])
    base_fields: dict[str, forms.Field] = {
        f"bola_{i}": forms.IntegerField(
            label=f"Bola {i}",
            min_value=1,
            max_value=max_bola,
            widget=forms.NumberInput(
                attrs={
                    "class": "w-full rounded border border-gray-300 px-3 py-2 text-center focus:border-primary-500 focus:outline-none focus:ring-1 focus:ring-primary-500",
                    "placeholder": f"Bola {i}",
                    "inputmode": "numeric",
                }
            ),
        )
        for i in range(1, num_bolas + 1)
    }
    for i in range(1, num_especiales + 1):
        label = cfg["numeros_especiales"][i - 1]
        min_esp, max_esp = rangos_especiales.get(label, (0, None))
        base_fields[f"especial_{i}"] = forms.IntegerField(
            label=label,
            min_value=min_esp,
            max_value=max_esp,
            required=True,
            widget=forms.NumberInput(
                attrs={
                    "class": "w-full rounded border border-gray-300 px-3 py-2 text-center focus:border-primary-500 focus:outline-none focus:ring-1 focus:ring-primary-500",
                    "placeholder": label,
                    "inputmode": "numeric",
                }
            ),
        )
    return type("SorteoDinamicoForm", (SorteoForm,), base_fields)
