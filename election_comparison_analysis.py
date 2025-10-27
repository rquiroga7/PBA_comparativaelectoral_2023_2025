import json
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import plotly.express as px
import plotly.graph_objects as go

def process_2023_data(csv_file_path: str) -> dict:
    """
    Procesar datos electorales de 2023 desde CSV y agregar por circuito_id.
    Votos LLA incluyen JUNTOS POR EL CAMBIO + LA LIBERTAD AVANZA.

    Args:
        csv_file_path: Ruta al archivo CSV de 2023

    Returns:
        dict: Datos agregados por circuito_id con votos totales y LLA
    """
    print("Procesando datos de 2023...")

    # Leer archivo CSV
    df = pd.read_csv(csv_file_path)

    # Filtrar solo votos positivos
    df_positive = df[df['votos_tipo'] == 'POSITIVO']

    # Agrupar por circuito_id y agregar
    circuit_data = defaultdict(lambda: {
        'circuito_id': '',
        'seccion_nombre': '',
        'seccionprovincial_id': '',
        'total_votes_2023': 0,
        'lla_votes_2023': 0,
        'parties_count': 0,
        'jxc_votes_2023': 0,           # votos JUNTOS POR EL CAMBIO (separado)
        'lla_only_votes_2023': 0      # votos LA LIBERTAD AVANZA (separado)
    })

    # Procesar cada fila
    for _, row in df_positive.iterrows():
        circuito_id = str(row['circuito_id']).zfill(5)  # Asegurar formato de 5 dígitos
        agrupacion = str(row['agrupacion_nombre']).strip()

        circuit_data[circuito_id]['circuito_id'] = circuito_id
        circuit_data[circuito_id]['seccion_nombre'] = row['seccion_nombre']
        # intentar leer seccionprovincial_id (desde CSV 'seccionprovincial_id')
        try:
            sp = row.get('seccionprovincial_id', '')
            if pd.notna(sp) and str(sp).strip() != '':
                try:
                    sp_val = int(float(sp))
                    circuit_data[circuito_id]['seccionprovincial_id'] = str(sp_val).zfill(2)
                except Exception:
                    circuit_data[circuito_id]['seccionprovincial_id'] = str(sp).strip()
        except Exception:
            circuit_data[circuito_id]['seccionprovincial_id'] = ''
        circuit_data[circuito_id]['total_votes_2023'] += int(row['votos_cantidad'])

        # Verificar votos LLA (JUNTOS POR EL CAMBIO + LA LIBERTAD AVANZA)
        # Mantener el campo 'lla_votes_2023' como estaba (combinado) para compatibilidad
        if 'LA LIBERTAD AVANZA' in agrupacion.upper():
            circuit_data[circuito_id]['lla_votes_2023'] += int(row['votos_cantidad'])
            circuit_data[circuito_id]['lla_only_votes_2023'] += int(row['votos_cantidad'])

        if 'JUNTOS POR EL CAMBIO' in agrupacion.upper():
            circuit_data[circuito_id]['lla_votes_2023'] += int(row['votos_cantidad'])
            circuit_data[circuito_id]['jxc_votes_2023'] += int(row['votos_cantidad'])

    # Contar partidos únicos por circuito
    parties_per_circuit = df_positive.groupby('circuito_id')['agrupacion_nombre'].nunique()
    for circuito_id, count in parties_per_circuit.items():
        circuito_id_str = str(circuito_id).zfill(5)
        circuit_data[circuito_id_str]['parties_count'] = count

    print(f"Procesados {len(circuit_data)} circuitos de datos de 2023")
    return dict(circuit_data)

def process_2025_data(json_file_path: str) -> dict:
    """
    Procesar datos electorales de 2025 desde JSON y agregar por circuitoId.

    Args:
        json_file_path: Ruta al archivo JSON de 2025

    Returns:
        dict: Datos agregados por circuitoId con votos totales y LLA
    """
    print("Procesando datos de 2025...")

    # Cargar datos JSON
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    circuit_data = defaultdict(lambda: {
        'circuito_id': '',
        'seccion_nombre': '',
        'seccionprovincial_id': '',
        'total_votes_2025': 0,
        'lla_votes_2025': 0,
        'parties_count': 0,
        'jxc_votes_2025': 0,          # votos JUNTOS POR EL CAMBIO (separado)
        'lla_only_votes_2025': 0      # votos LA LIBERTAD AVANZA (separado)
    })

    # Procesar cada entrada de circuito
    for entry in data:
        # Extraer metadatos del circuito
        metadata = entry.get('circuit_metadata', {})
        circuito_id = metadata.get('circuitoId', '')

        if not circuito_id:
            continue

        circuit_data[circuito_id]['circuito_id'] = circuito_id
        circuit_data[circuito_id]['seccion_nombre'] = metadata.get('name', '')
        # secprov en JSON contiene el id de seccion provincial
        try:
            sp = metadata.get('secprov', '')
            if sp is not None and str(sp).strip() != '':
                try:
                    sp_val = int(float(sp))
                    circuit_data[circuito_id]['seccionprovincial_id'] = str(sp_val).zfill(2)
                except Exception:
                    circuit_data[circuito_id]['seccionprovincial_id'] = str(sp).strip()
        except Exception:
            circuit_data[circuito_id]['seccionprovincial_id'] = ''

        # Extraer votos positivos
        valores_positivos = entry.get('valoresTotalizadosPositivos', [])

        # Sumar todos los votos para este circuito
        total_votes = 0
        lla_votes = 0
        jxc_votes = 0

        for party in valores_positivos:
            votes = party.get('votos', 0)
            nombre_agrupacion = party.get('nombreAgrupacion', '').upper()

            if isinstance(votes, (int, float)):
                total_votes += int(votes)

                # Verificar LLA (LA LIBERTAD AVANZA)
                if 'LA LIBERTAD AVANZA' in nombre_agrupacion:
                    lla_votes += int(votes)

                # Verificar JxC
                if 'JUNTOS POR EL CAMBIO' in nombre_agrupacion:
                    jxc_votes += int(votes)

        circuit_data[circuito_id]['total_votes_2025'] = total_votes
        circuit_data[circuito_id]['lla_votes_2025'] = lla_votes  # mantiene el comportamiento original
        circuit_data[circuito_id]['lla_only_votes_2025'] = lla_votes
        circuit_data[circuito_id]['jxc_votes_2025'] = jxc_votes
        circuit_data[circuito_id]['parties_count'] = len(valores_positivos)

    print(f"Procesados {len(circuit_data)} circuitos de datos de 2025")
    return dict(circuit_data)

def merge_and_calculate_differences(data_2023: dict, data_2025: dict) -> pd.DataFrame:
    """
    Fusionar datos de 2023 y 2025 y calcular diferencias.

    Args:
        data_2023: Datos procesados de 2023
        data_2025: Datos procesados de 2025

    Returns:
        pd.DataFrame: Datos fusionados con diferencias
    """
    print("Fusionando datos y calculando diferencias...")

    # Obtener todos los circuito_ids únicos
    all_circuitos = set(data_2023.keys()) | set(data_2025.keys())

    merged_data = []

    for circuito_id in all_circuitos:
        circuit_2023 = data_2023.get(circuito_id, {})
        circuit_2025 = data_2025.get(circuito_id, {})

        # Obtener valores, por defecto 0 si no están presentes
        total_2023 = circuit_2023.get('total_votes_2023', 0)
        total_2025 = circuit_2025.get('total_votes_2025', 0)
        lla_2023 = circuit_2023.get('lla_votes_2023', 0)
        lla_2025 = circuit_2025.get('lla_votes_2025', 0)

        # Calcular diferencias
        diff_total = total_2025 - total_2023
        diff_lla = lla_2025 - lla_2023

        merged_data.append({
            'circuito_id': circuito_id,
            'seccion_nombre': circuit_2025.get('seccion_nombre', circuit_2023.get('seccion_nombre', '')),
            'seccionprovincial_id': circuit_2025.get('seccionprovincial_id', circuit_2023.get('seccionprovincial_id', '')),
            'total_votes_2023': total_2023,
            'total_votes_2025': total_2025,
            'lla_votes_2023': lla_2023,
            'lla_votes_2025': lla_2025,
            'diff_total_votes': diff_total,
            'diff_lla_votes': diff_lla,
            'parties_2023': circuit_2023.get('parties_count', 0),
            'parties_2025': circuit_2025.get('parties_count', 0),
            'jxc_votes_2023': circuit_2023.get('jxc_votes_2023', 0),
            'lla_only_votes_2023': circuit_2023.get('lla_only_votes_2023', 0),
            'lla_only_votes_2025': circuit_2025.get('lla_only_votes_2025', circuit_2025.get('lla_votes_2025', 0))
        })

    df = pd.DataFrame(merged_data)

    # Filtrar circuitos sin votos en ambos años
    df = df[(df['total_votes_2023'] > 0) | (df['total_votes_2025'] > 0)]

    # Filtrar circuitos con >1000 votos totales en 2025
    df = df[df['total_votes_2025'] > 1000]

    print(f"Datos fusionados para {len(df)} circuitos (filtrados para >1000 votos en 2025)")
    return df

def create_absolute_differences_plot(df: pd.DataFrame, output_file: str = 'absolute_differences_plot.png'):
    """
    Crear gráfico de dispersión de diferencias absolutas de votos: (2025-2023) total vs (2025-2023) LLA.

    Args:
        df: DataFrame con datos fusionados
        output_file: Ruta para guardar el gráfico
    """
    print("Creando gráfico de dispersión de diferencias absolutas...")

    # Filtrar circuitos sin datos de 2023
    plot_df = df[(df['total_votes_2023'] > 0) & (df['lla_votes_2023'] > 0)].copy()

    print(f"Graficando {len(plot_df)} circuitos")

    # Crear el gráfico
    plt.figure(figsize=(8, 8))

    # Graficar puntos de dispersión
    plt.scatter(plot_df['diff_lla_votes'], plot_df['diff_total_votes'],
               alpha=0.6, s=50, color='green', edgecolors='black', linewidth=0.5)

    # Agregar línea de regresión
    if len(plot_df) > 1:
        X = np.array(plot_df['diff_lla_votes']).reshape(-1, 1)
        y = np.array(plot_df['diff_total_votes'])

        reg = LinearRegression()
        reg.fit(X, y)
        y_pred = reg.predict(X)

        # Graficar línea de regresión
        plt.plot(plot_df['diff_lla_votes'], y_pred, color='red', linewidth=2,
                label=f'Línea de Regresión (R² = {r2_score(y, y_pred):.3f})')

        # Agregar ecuación de regresión
        slope = reg.coef_[0]
        intercept = reg.intercept_
        plt.title(f'Caída en la participación versus caída de votos LLA+JxC\n', fontsize=14, fontweight='bold')

    plt.xlabel('Diferencia de Votos LLA+JxC (2025-2023)', fontsize=12)
    plt.ylabel('Diferencia en Votos Totales (2025-2023)', fontsize=12)
    plt.grid(True, alpha=0.3)

    # Agregar líneas de referencia oscuras
    plt.axhline(y=0, color='black', linewidth=2, alpha=0.8)
    plt.axvline(x=0, color='black', linewidth=2, alpha=0.8)

    # Establecer rangos fijos para ambos ejes
    plt.xlim(-15000, 1000)
    plt.ylim(-15000, 1000)

    # Agregar leyenda
    plt.legend()

    # Agregar texto de estadísticas
    if len(plot_df) > 0:
        stats_text = f"""
        Circuitos: {len(plot_df)}
        Media Δ Total: {plot_df['diff_total_votes'].mean():,.0f}
        Media Δ LLA: {plot_df['diff_lla_votes'].mean():,.0f}
        Correlación: {plot_df['diff_lla_votes'].corr(plot_df['diff_total_votes']):.3f}
        """
        plt.text(0.65, 0.18, stats_text, transform=plt.gca().transAxes,
                 verticalalignment='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Agregar nota al pie explicando el procedimiento y el filtrado
    footnote_text = (
        "Procedimiento: Análisis de diferencias absolutas de votos entre 2023 y 2025 a nivel de circuito."
        "Se utilizan las elecciones de senadores y diputados provinciales en Prov Bs As."
        "Filtrado: Se filtran los 1047 circuitos originales a los de >1000 votos en 2025 y una relación de votos totales 2023/2025 entre 0.8-1.2."
        
    )

    # Ajustar el layout para maximizar el área del gráfico
    plt.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.15)

    # Agregar la nota al pie (más estrecha y mejor posicionada)
    plt.figtext(0.08, 0.03, footnote_text, wrap=True, fontsize=7, ha='left',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    plt.savefig(output_file, dpi=300, bbox_inches='tight', pad_inches=0.1)
    
    print(f"Gráfico de diferencias absolutas guardado como: {output_file}")
    plt.show()

def create_interactive_absolute_differences_plot(df: pd.DataFrame, output_file: str = 'interactive_absolute_differences.html'):
    """
    Crear gráfico interactivo de Plotly de diferencias absolutas de votos.

    Args:
        df: DataFrame con datos fusionados
        output_file: Ruta para guardar el gráfico HTML interactivo
    """
    print("Creando gráfico interactivo de diferencias absolutas con Plotly...")

    # Filtrar circuitos sin datos de 2023
    plot_df = df[(df['total_votes_2023'] > 0) & (df['lla_votes_2023'] > 0)].copy()

    print(f"Graficando {len(plot_df)} circuitos")

    # Crear texto de hover con información detallada
    hover_text = []
    for _, row in plot_df.iterrows():
        # calcular proporción LLA en 2023 (evitar división por cero)
        share = 0.0
        if row['total_votes_2023'] and row['total_votes_2023'] > 0:
            share = row['lla_votes_2023'] / row['total_votes_2023']
        hover_text.append(
            f"<b>ID Circuito:</b> {row['circuito_id']}<br>"
            f"<b>Sección:</b> {row['seccion_nombre']}<br>"
            f"<b>Δ LLA:</b> {row['diff_lla_votes']:,}<br>"
            f"<b>Δ Total:</b> {row['diff_total_votes']:,}<br>"
            f"<b>Votos Totales 2023:</b> {row['total_votes_2023']:,}<br>"
            f"<b>Votos Totales 2025:</b> {row['total_votes_2025']:,}<br>"
            f"<b>Votos LLA+JxC 2023:</b> {row['lla_votes_2023']:,}<br>"  # updated label
            f"<b>Votos LLA+JxC 2025:</b> {row['lla_votes_2025']:,}"
            f"<br><b>Votos JxC 2023:</b> {row.get('jxc_votes_2023', 0):,}"
            f"<br><b>Votos LLA 2023:</b> {row.get('lla_only_votes_2023', 0):,}"  # was '(solo)'
            f"<br><b>Votos LLA 2025:</b> {row.get('lla_only_votes_2025', row.get('lla_votes_2025', 0)):,}"  # was '(solo)'
            f"<br><b>LLA share 2023:</b> {share:.2%}"
        )

    # Añadir columna de proporción y crear 5 bins (quintiles) basados en la proporción LLA 2023
    plot_df = plot_df.copy()
    # Definir función segura para proporciones
    def _safe_share(row, numerator_col):
        try:
            total = row['total_votes_2023']
            return (row[numerator_col] / total) if total and total > 0 else 0.0
        except Exception:
            return 0.0

    # Proporciones para 3 esquemas: LLA+JxC (combinado), LLA solo, JxC solo
    plot_df['lla_plus_jxc_share_2023'] = plot_df.apply(lambda r: _safe_share(r, 'lla_votes_2023'), axis=1)
    plot_df['lla_share_2023'] = plot_df.apply(lambda r: _safe_share(r, 'lla_only_votes_2023'), axis=1)
    plot_df['jxc_share_2023'] = plot_df.apply(lambda r: _safe_share(r, 'jxc_votes_2023'), axis=1)

    # función para crear quintiles/5 bins con fallback
    def _make_quintiles(series):
        try:
            return pd.qcut(series, q=5, labels=False) + 1
        except Exception:
            return (series.rank(pct=True) * 5).apply(lambda v: min(int(np.ceil(v)), 5))

    plot_df['bin_lla_plus_jxc'] = _make_quintiles(plot_df['lla_plus_jxc_share_2023'])
    plot_df['bin_lla'] = _make_quintiles(plot_df['lla_share_2023'])
    plot_df['bin_jxc'] = _make_quintiles(plot_df['jxc_share_2023'])

    # Crear el gráfico de dispersión
    fig = go.Figure()

    # Colorear por bin (valores 1..5) usando una colorscale y mostrar colorbar con ticks por quintil
    bin_colorscale = 'Viridis'

    # Inicial: usar LLA+JxC quintiles
    fig.add_trace(go.Scatter(
        x=plot_df['diff_lla_votes'],
        y=plot_df['diff_total_votes'],
        mode='markers',
        marker=dict(
            size=9,
            color=plot_df['bin_lla_plus_jxc'],
            colorscale=bin_colorscale,
            cmin=1,
            cmax=5,
            colorbar=dict(
                title='LLA+JxC quintil 2023',
                tickvals=[1,2,3,4,5],
                ticktext=['Q1','Q2','Q3','Q4','Q5'],
                len=0.6,
            ),
            opacity=0.85,
            line=dict(width=1, color='black')
        ),
        text=hover_text,
        hovertemplate='%{text}<extra></extra>',
        name='Circuitos',
        hoverlabel=dict(font_size=16)
    ))

    # Agregar línea de regresión
    if len(plot_df) > 1:
        X = np.array(plot_df['diff_lla_votes']).reshape(-1, 1)
        y = np.array(plot_df['diff_total_votes'])

        reg = LinearRegression()
        reg.fit(X, y)
        y_pred = reg.predict(X)

        # Ordenar para línea suave
        sort_idx = np.argsort(plot_df['diff_lla_votes'])
        x_sorted = plot_df['diff_lla_votes'].iloc[sort_idx]
        y_pred_sorted = y_pred[sort_idx]

        fig.add_trace(go.Scatter(
            x=x_sorted,
            y=y_pred_sorted,
            mode='lines',
            line=dict(color='red', width=3),
            name=f'Línea de Regresión (R² = {r2_score(y, y_pred):.3f})'
        ))

    # Establecer rangos fijos para ambos ejes
    axis_range = [-15000, 1000]

    # Actualizar diseño
    fig.update_layout(
        title=dict(
            text='Interactivo: Diferencias Absolutas de Votos (Total vs LLA)<br>' +
                 f'<sup>Circuitos filtrados >1000 votos en 2025 | {len(plot_df)} circuitos mostrados</sup>',
            x=0.5,
            font=dict(size=28)
        ),
        xaxis=dict(
            title='Diferencia de Votos LLA (2025-2023)',
            title_font=dict(size=20),
            tickfont=dict(size=16),
            gridcolor='lightgray',
            range=axis_range
        ),
        yaxis=dict(
            title='Diferencia en Votos Totales (2025-2023)',
            title_font=dict(size=20),
            tickfont=dict(size=16),
            gridcolor='lightgray',
            range=axis_range
        ),
        plot_bgcolor='white',
        hovermode='closest',
        width=2048,
        height=2048,
        legend=dict(font=dict(size=18)),
        font=dict(size=16)  # base font for annotations/menus
    )

    # Ajustar hoverlabel y colorbar tamaños
    # aplicar a trace 0 (scatter de circuitos)
    fig.data[0].update(hoverlabel=dict(font_size=20))
    # ajustar colorbar fuente si existe
    if 'marker' in fig.data[0].to_plotly_json() and fig.data[0].marker.colorbar is not None:
        try:
            fig.data[0].marker.colorbar.title = 'LLA quintil 2023'
            fig.data[0].marker.colorbar.tickfont = dict(size=14)
            fig.data[0].marker.colorbar.titlefont = dict(size=16)
        except Exception:
            pass

    # aumentar tamaño de anotaciones
    for i, ann in enumerate(fig.layout.annotations):
        try:
            if i == 0:
                # footnote
                ann.font.size = 14
            else:
                ann.font.size = 16
        except Exception:
            pass

    # Aumentar tamaño de fuente del dropdown
    if fig.layout.updatemenus:
        for um in fig.layout.updatemenus:
            um.font = dict(size=14)

    # Agregar anotación detallada de nota al pie
    footnote_text = (
        "<b>Procedimiento:</b> Análisis de diferencias absolutas de votos entre 2023 y 2025 a nivel de circuito.<br>"
        "<b>Cálculo LLA:</b> 2023 incluye JUNTOS POR EL CAMBIO + LA LIBERTAD AVANZA.<br>"
        "<b>Filtrado:</b> Circuitos con >1000 votos totales en 2025.<br>"
        "<b>Diferencias Absolutas:</b> ΔTotal = 2025-2023, ΔLLA = 2025-2023."
    )

    fig.add_annotation(
        x=0.02,
        y=-0.15,
        xref="paper",
        yref="paper",
        text=footnote_text,
        showarrow=False,
        font=dict(size=10),
        bgcolor="lightyellow",
        bordercolor="black",
        borderwidth=1,
        borderpad=4,
        align="left"
    )

    # Agregar anotación de estadísticas
    stats_text = (
        f"Circuitos: {len(plot_df)}<br>"
        f"Media Δ LLA: {plot_df['diff_lla_votes'].mean():,.0f}<br>"
        f"Media Δ Total: {plot_df['diff_total_votes'].mean():,.0f}<br>"
        f"Correlación: {plot_df['diff_lla_votes'].corr(plot_df['diff_total_votes']):.3f}"
    )

    fig.add_annotation(
        x=0.02,
        y=0.98,
        xref="paper",
        yref="paper",
        text=stats_text,
        showarrow=False,
        font=dict(size=12),
        bgcolor="white",
        bordercolor="black",
        borderwidth=1,
        borderpad=4
    )

    # --- Añadir dropdown para filtrar por seccion_nombre (circuito nombre) ---
    # Preparar grupos por seccion_nombre
    groups = {}
    for _, row in plot_df.iterrows():
        name = row['seccion_nombre'] if pd.notna(row['seccion_nombre']) else ''
        if name not in groups:
            groups[name] = {'x': [], 'y': [], 'text': []}
        groups[name]['x'].append(row['diff_lla_votes'])
        groups[name]['y'].append(row['diff_total_votes'])
        groups[name]['text'].append(
            f"<b>ID Circuito:</b> {row['circuito_id']}<br>"
            f"<b>Sección:</b> {row['seccion_nombre']}<br>"
            f"<b>Δ LLA:</b> {row['diff_lla_votes']:,}<br>"
            f"<b>Δ Total:</b> {row['diff_total_votes']:,}"
        )

    # Construir botones para cada grupo y un botón 'All'
    buttons = []

    # Botón 'All' (restaurar todos los puntos)
    buttons.append({
        'label': 'All',
        'method': 'restyle',
        'args': [
            {
                'x': [plot_df['diff_lla_votes'].tolist()],
                'y': [plot_df['diff_total_votes'].tolist()],
                'text': [hover_text]
            },
            [0]  # aplicar al primer trace (scatter de circuitos)
        ],
        'args2': [  # args2 para cuando se relayout o reset es necesario
            {
                'x': [plot_df['diff_lla_votes'].tolist()],
                'y': [plot_df['diff_total_votes'].tolist()],
                'text': [hover_text]
            },
            [0]
        ]
    })

    # Agregar un botón por seccion_nombre (ordenado)
    for name in sorted(groups.keys()):
        label = name if name != '' else '(sin nombre)'
        buttons.append({
            'label': label,
            'method': 'restyle',
            'args': [
                {
                    'x': [groups[name]['x']],
                    'y': [groups[name]['y']],
                    'text': [groups[name]['text']]
                },
                [0]
            ]
        })

    updatemenu = [
        dict(
            buttons=buttons,
            direction='down',
            showactive=True,
            x=0.0,
            xanchor='left',
            y=1.12,
            yanchor='top'
        )
    ]

    # Mantener menú de filtrado y añadir menú para cambiar esquema de color
    # Construir menú de esquemas de color
    color_buttons = []
    schemes = [
        ("LLA+JxC quintil 2023", 'bin_lla_plus_jxc'),
        ("LLA quintil 2023", 'bin_lla'),
        ("JxC quintil 2023", 'bin_jxc')
    ]
    for label, col in schemes:
        color_buttons.append({
            'label': label,
            'method': 'restyle',
            'args': [
                {
                    'marker.color': [plot_df[col].tolist()],
                    'marker.cmin': [1],
                    'marker.cmax': [5],
                    'marker.colorbar.title': [label],
                    'marker.colorbar.tickvals': [[1,2,3,4,5]],
                    'marker.colorbar.ticktext': [['Q1','Q2','Q3','Q4','Q5']]
                },
                [0]
            ]
        })

    color_updatemenu = [
        dict(
            buttons=color_buttons,
            direction='down',
            showactive=True,
            x=1.0,
            xanchor='right',
            y=1.12,
            yanchor='top'
        )
    ]

    # Combinar ambos menús (filtro de sección a la izquierda, esquema de color a la derecha)
    fig.update_layout(updatemenus=updatemenu + color_updatemenu)

    # Guardar como HTML
    fig.write_html(output_file)
    print(f"Gráfico interactivo de diferencias absolutas guardado como: {output_file}")

    # Mostrar el gráfico
    fig.show()

def create_interactive_quintile_regression_plot(df: pd.DataFrame, output_file: str = 'interactive_quintile_regressions.html'):
    """
    Crear un gráfico Plotly separado que muestra regresiones por quintil.

    Para cada esquema (LLA+JxC, LLA, JxC) se crean 5 grupos (quintiles) basados en la proporción en 2023
    y se ajusta una regresión lineal por grupo; el usuario selecciona el esquema mediante un dropdown.
    """
    print("Creando gráfico de regresiones por quintil...")

    plot_df = df[(df['total_votes_2023'] > 0) & (df['lla_votes_2023'] > 0)].copy()

    # Calcular shares como en la otra función
    def _safe_share(row, numerator_col):
        try:
            total = row['total_votes_2023']
            return (row[numerator_col] / total) if total and total > 0 else 0.0
        except Exception:
            return 0.0

    plot_df['lla_plus_jxc_share_2023'] = plot_df.apply(lambda r: _safe_share(r, 'lla_votes_2023'), axis=1)
    plot_df['lla_share_2023'] = plot_df.apply(lambda r: _safe_share(r, 'lla_only_votes_2023'), axis=1)
    plot_df['jxc_share_2023'] = plot_df.apply(lambda r: _safe_share(r, 'jxc_votes_2023'), axis=1)

    def _make_quintiles(series):
        try:
            return pd.qcut(series, q=5, labels=False) + 1
        except Exception:
            return (series.rank(pct=True) * 5).apply(lambda v: min(int(np.ceil(v)), 5))

    plot_df['bin_lla_plus_jxc'] = _make_quintiles(plot_df['lla_plus_jxc_share_2023'])
    plot_df['bin_lla'] = _make_quintiles(plot_df['lla_share_2023'])
    plot_df['bin_jxc'] = _make_quintiles(plot_df['jxc_share_2023'])

    # hover text as a Series indexed by plot_df.index so we can select by sel.index safely
    hover_list = []
    for _, row in plot_df.iterrows():
        share = row['lla_plus_jxc_share_2023']
        hover_list.append(
            f"ID: {row['circuito_id']}<br>Sección: {row['seccion_nombre']}<br>LLA+JxC 2023: {row['lla_votes_2023']:,}<br>LLA+JxC 2025: {row['lla_votes_2025']:,}<br>LLA 2023: {row.get('lla_only_votes_2023',0):,}<br>JxC 2023: {row.get('jxc_votes_2023',0):,}<br>LLA share 2023: {share:.2%}"
        )
    hover_text = pd.Series(hover_list, index=plot_df.index)

    # schemes definition
    schemes = [
        ('LLA+JxC', 'bin_lla_plus_jxc'),
        ('LLA', 'bin_lla'),
        ('JxC', 'bin_jxc')
    ]

    # colors for 5 bins (discrete)
    colors = ['#2b83ba', '#7fbf7b', '#fdae61', '#f46d43', '#d73027']

    fig = go.Figure()

    # For each scheme, create 5 scatter traces (points) and 5 regression traces (lines)
    # We'll keep the order: for scheme i, traces indices range base..base+9 (5 scatters +5 lines)
    scheme_trace_info = []  # store start index per scheme
    for scheme_idx, (scheme_label, bin_col) in enumerate(schemes):
        base_idx = len(fig.data)
        scheme_trace_info.append((scheme_label, base_idx))

        for b in range(1, 6):
            sel = plot_df[plot_df[bin_col] == b]
            # scatter for bin
            fig.add_trace(go.Scatter(
                x=sel['diff_lla_votes'],
                y=sel['diff_total_votes'],
                mode='markers',
                marker=dict(color=colors[b-1], size=8, line=dict(width=0.5, color='black')),
                name=f'{scheme_label} Q{b} (points)',
                text=hover_text.loc[sel.index].tolist() if len(sel) > 0 else [],
                hovertemplate='%{text}<extra></extra>',
                visible=(scheme_idx == 0)  # only first scheme visible initially
            ))

        # add regression lines for each bin
        for b in range(1, 6):
            sel = plot_df[plot_df[bin_col] == b]
            if len(sel) > 1:
                X = np.array(sel['diff_lla_votes']).reshape(-1, 1)
                y = np.array(sel['diff_total_votes'])
                reg = LinearRegression()
                reg.fit(X, y)
                xs = np.linspace(sel['diff_lla_votes'].min(), sel['diff_lla_votes'].max(), 50)
                ys = reg.predict(xs.reshape(-1,1))
                fig.add_trace(go.Scatter(
                    x=xs,
                    y=ys,
                    mode='lines',
                    line=dict(color=colors[b-1], width=3),
                    name=f'{scheme_label} Q{b} (reg)',
                    showlegend=True,
                    visible=(scheme_idx == 0)
                ))
            else:
                # empty invisible line to keep trace indexing consistent
                fig.add_trace(go.Scatter(x=[], y=[], mode='lines', line=dict(color=colors[b-1], width=3), name=f'{scheme_label} Q{b} (reg)', visible=(scheme_idx == 0)))

    # layout
    axis_range = [-15000, 1000]
    fig.update_layout(
        title=f'Regresiones por quintil (elige esquema en dropdown) - {len(plot_df)} circuitos',
        xaxis=dict(title='Diferencia de Votos LLA (2025-2023)', range=axis_range, gridcolor='lightgray', title_font=dict(size=18), tickfont=dict(size=14)),
        yaxis=dict(title='Diferencia en Votos Totales (2025-2023)', range=axis_range, gridcolor='lightgray', title_font=dict(size=18), tickfont=dict(size=14)),
        width=1400,
        height=1000,
        legend=dict(font=dict(size=12))
    )

    # Build dropdown to toggle which set of 10 traces is visible
    buttons = []
    total_traces_per_scheme = 10
    for idx, (scheme_label, base_idx) in enumerate(scheme_trace_info):
        visibility = [False] * (len(fig.data))
        # enable traces base_idx .. base_idx+9
        for t in range(base_idx, base_idx + total_traces_per_scheme):
            if t < len(visibility):
                visibility[t] = True
        buttons.append(dict(
            label=scheme_label,
            method='update',
            args=[{'visible': visibility},
                  {'title': f'Regresiones por quintil - {scheme_label} (n={len(plot_df)})'}]
        ))

    fig.update_layout(
        updatemenus=[dict(active=0, buttons=buttons, x=0.02, xanchor='left', y=1.12, yanchor='top')]
    )

    fig.write_html(output_file)
    print(f"Gráfico de regresiones por quintil guardado como: {output_file}")
    fig.show()

def create_interactive_regressions_by_seccion(df: pd.DataFrame, output_file: str = 'interactive_regressions_by_seccion.html', top_n: int = 8):
    """
    Crear un gráfico Plotly que genera una regresión lineal para cada una de las top N `seccion_nombre`.

    Selecciona las `top_n` secciones con más circuitos en el DataFrame y para cada una traza los
    puntos (diff_lla_votes vs diff_total_votes) y una línea de regresión.
    """
    print(f"Creando gráfico de regresiones por seccion (top {top_n})...")

    plot_df = df[(df['total_votes_2023'] > 0) & (df['lla_votes_2023'] > 0)].copy()

    # Asegurarse de que exista la columna seccionprovincial_id
    if 'seccionprovincial_id' not in plot_df.columns:
        print('La columna seccionprovincial_id no está presente en el DataFrame. Ejecuta el procesamiento de datos primero.')
        return

    # Normalizar ids vacíos
    plot_df['seccionprovincial_id'] = plot_df['seccionprovincial_id'].fillna('(sin id)')

    # Crear una columna normalizada sin ceros a la izquierda para facilitar matching (e.g., '01' -> '1')
    def _normalize_id(v):
        try:
            s = str(v).strip()
            if s == '' or s.lower().startswith('sin'):
                return '(sin id)'
            # intentar convertir a int para quitar ceros a la izquierda
            return str(int(float(s)))
        except Exception:
            return s

    plot_df['seccionprovincial_id_norm'] = plot_df['seccionprovincial_id'].apply(_normalize_id)

    # Prefer explicitly plotting seccionprovincial_id 1..8 (user request). Keep only those present.
    desired = [str(i) for i in range(1, 9)]
    existing = list(plot_df['seccionprovincial_id_norm'].unique())
    top_sections = [s for s in desired if s in existing]

    # If none of 1..8 are present, fallback to top_n by count
    if not top_sections:
        top_sections = plot_df['seccionprovincial_id'].value_counts().nlargest(top_n).index.tolist()
    if not top_sections:
        print('No hay secciones válidas para graficar.')
        return

    colors = px.colors.qualitative.Dark24

    fig = go.Figure()

    # We'll create two traces per section: scatter (points) and regression (line)
    # Keep a mapping of trace indices for building the dropdown
    trace_indices = {}
    for i, section in enumerate(top_sections):
        # section here corresponds to normalized id (e.g., '1','2',...)
        sel = plot_df[plot_df['seccionprovincial_id_norm'] == section]
        color = colors[i % len(colors)]

        scatter_trace = go.Scatter(
            x=sel['diff_lla_votes'],
            y=sel['diff_total_votes'],
            mode='markers',
            marker=dict(size=8, color=color, line=dict(width=0.8, color='black')),
            name=f'SecProv {section} (n={len(sel)})',
            text=[f"ID: {r['circuito_id']}<br>SecciónProv: {r['seccionprovincial_id_norm']}<br>SecciónNombre: {r['seccion_nombre']}<br>ΔLLA: {r['diff_lla_votes']:,}<br>ΔTotal: {r['diff_total_votes']:,}" for _, r in sel.iterrows()],
            hovertemplate='%{text}<extra></extra>',
            visible=True
        )

        # regression line if enough points
        if len(sel) > 1:
            X = np.array(sel['diff_lla_votes']).reshape(-1, 1)
            y = np.array(sel['diff_total_votes'])
            reg = LinearRegression()
            reg.fit(X, y)

            xs = np.linspace(sel['diff_lla_votes'].min(), sel['diff_lla_votes'].max(), 100)
            ys = reg.predict(xs.reshape(-1, 1))

            reg_trace = go.Scatter(
                x=xs,
                y=ys,
                mode='lines',
                line=dict(color=color, width=3),
                name=f'SecProv {section} (reg) - slope={reg.coef_[0]:.3f}',
                hoverinfo='skip',
                visible=True
            )
        else:
            reg_trace = go.Scatter(x=[], y=[], mode='lines', line=dict(color=color, width=3), name=f'SecProv {section} (reg)', visible=True)

        # add traces and store their indices
        base_idx = len(fig.data)
        fig.add_trace(scatter_trace)
        fig.add_trace(reg_trace)
    trace_indices[section] = (base_idx, base_idx + 1)

    # Build dropdown buttons: 'All' plus one per seccionprovincial_id
    buttons = []

    # All button: make every trace visible
    all_visible = [True] * len(fig.data)
    buttons.append(dict(
        label='All',
        method='update',
        args=[{'visible': all_visible}, {'title': f'Regresiones por SecciónProv - All (n={len(plot_df)})'}]
    ))

    # Individual section buttons
    for section, (s_idx, r_idx) in trace_indices.items():
        vis = [False] * len(fig.data)
        vis[s_idx] = True
        vis[r_idx] = True
        count_n = plot_df[plot_df['seccionprovincial_id_norm'] == section].shape[0]
        buttons.append(dict(
            label=f'SecProv {section}',
            method='update',
            args=[{'visible': vis}, {'title': f'Regresiones por SecciónProv - {section} (n={count_n})'}]
        ))

    fig.update_layout(updatemenus=[dict(active=0, buttons=buttons, x=0.02, xanchor='left', y=1.12, yanchor='top')])

    axis_range = [-15000, 1000]
    fig.update_layout(
        title=f'Regresiones por Sección (Top {top_n} por cantidad de circuitos)',
        xaxis=dict(title='Diferencia de Votos LLA (2025-2023)', range=axis_range, gridcolor='lightgray'),
        yaxis=dict(title='Diferencia en Votos Totales (2025-2023)', range=axis_range, gridcolor='lightgray'),
        width=1400,
        height=900,
        legend=dict(font=dict(size=12))
    )

    # Agregar nota y estadísticas rápidas
    stats_text = (
        f"Circuitos mostrados: {len(plot_df)} | Top secciones: {', '.join(top_sections)}"
    )
    fig.add_annotation(x=0.01, y=0.01, xref='paper', yref='paper', text=stats_text, showarrow=False, font=dict(size=10), bgcolor='white')

    fig.write_html(output_file)
    print(f"Gráfico de regresiones por seccion guardado como: {output_file}")
    fig.show()

def main():
    """
    Función principal para procesar datos electorales y crear análisis.
    """
    # Rutas de archivos
    csv_2023_path = "filteredPBAcargo56_2023.csv"
    json_2025_path = "electores_circuitos_2025.json"

    # Procesar datos
    data_2023 = process_2023_data(csv_2023_path)
    data_2025 = process_2025_data(json_2025_path)

    # Fusionar y calcular diferencias
    merged_df = merge_and_calculate_differences(data_2023, data_2025)

    # Mostrar estadísticas resumidas
    print("\n" + "="*60)
    print("ESTADÍSTICAS RESUMIDAS")
    print("="*60)
    print(f"Circuitos totales analizados: {len(merged_df)}")
    print(f"Circuitos con datos en ambos años: {len(merged_df[(merged_df['total_votes_2023'] > 0) & (merged_df['total_votes_2025'] > 0)])}")
    print(f"Circuitos solo en 2023: {len(merged_df[(merged_df['total_votes_2023'] > 0) & (merged_df['total_votes_2025'] == 0)])}")
    print(f"Circuitos solo en 2025: {len(merged_df[(merged_df['total_votes_2023'] == 0) & (merged_df['total_votes_2025'] > 0)])}")

    print("\nVotos Totales:")
    print(f"  2023: {merged_df['total_votes_2023'].sum():,}")
    print(f"  2025: {merged_df['total_votes_2025'].sum():,}")
    print(f"  Diferencia: {merged_df['total_votes_2025'].sum() - merged_df['total_votes_2023'].sum():,}")

    print("\nVotos LLA (JUNTOS POR EL CAMBIO + LA LIBERTAD AVANZA):")
    print(f"  2023: {merged_df['lla_votes_2023'].sum():,}")
    print(f"  2025: {merged_df['lla_votes_2025'].sum():,}")
    print(f"  Diferencia: {merged_df['lla_votes_2025'].sum() - merged_df['lla_votes_2023'].sum():,}")

    # Guardar datos fusionados en CSV
    output_csv = 'analisis_diferencias_absolutas_filtrado.csv'
    merged_df.to_csv(output_csv, index=False)
    print(f"\nResultados detallados guardados en: {output_csv}")

    # Crear gráficos de diferencias absolutas
    output_abs_plot = 'diferencias_absolutas_plot.png'
    create_absolute_differences_plot(merged_df, output_abs_plot)

    output_abs_plotly = 'diferencias_absolutas_interactivo.html'
    create_interactive_absolute_differences_plot(merged_df, output_abs_plotly)

    # nuevo: crear gráfico con regresiones por quintil
    output_quintil_reg = 'diferencias_absolutas_quintil_regresiones.html'
    create_interactive_quintile_regression_plot(merged_df, output_quintil_reg)

    # nuevo: crear gráfico con regresiones por seccion (top 8 secciones)
    output_seccion_reg = 'diferencias_absolutas_regresiones_seccion_top8.html'
    create_interactive_regressions_by_seccion(merged_df, output_seccion_reg, top_n=8)

    # Mostrar circuitos principales por diferencia en votos totales
    print("\n" + "="*80)
    print("TOP 10 CIRCUITOS POR DIFERENCIA EN VOTOS TOTALES")
    print("="*80)

    top_diff_total = merged_df.nlargest(10, 'diff_total_votes')[['circuito_id', 'seccion_nombre', 'diff_total_votes', 'diff_lla_votes']]
    for _, row in top_diff_total.iterrows():
        print(f"{row['circuito_id']:>5} - {row['seccion_nombre']:<20} | Dif Total: {row['diff_total_votes']:>8} | Dif LLA: {row['diff_lla_votes']:>8}")

    print("\n" + "="*80)
    print("TOP 10 CIRCUITOS POR DIFERENCIA EN VOTOS LLA")
    print("="*80)

    top_diff_lla = merged_df.nlargest(10, 'diff_lla_votes')[['circuito_id', 'seccion_nombre', 'diff_total_votes', 'diff_lla_votes']]
    for _, row in top_diff_lla.iterrows():
        print(f"{row['circuito_id']:>5} - {row['seccion_nombre']:<20} | Dif Total: {row['diff_total_votes']:>8} | Dif LLA: {row['diff_lla_votes']:>8}")

if __name__ == "__main__":
    main()
