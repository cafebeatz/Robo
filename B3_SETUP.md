# Analisador B3 — modo exclusivamente analítico

O módulo `b3_analyzer.py` adiciona uma API independente para receber ticks de WIN e WDO, consolidar candles M1 e gerar sinais preliminares com entrada, stop loss e alvo. **Não existe rota de envio de ordens neste módulo.**

## Estado atual

- API montada em `/api/b3`.
- `GET /api/b3/status`: estado do feed, idade do último tick e métricas de latência (mínima, média, p50, p95 e máxima) em janela móvel de até 1.000 ticks por ativo.
- `POST /api/b3/tick`: entrada de um tick recebido por um adaptador externo.
- `GET /api/b3/signals`: sinais paper gerados.
- `WS /api/b3/stream`: transmissão de ticks e sinais em tempo real.
- Símbolos aceitos: contratos com prefixo WIN ou WDO (por exemplo, WINF27 e WDOF27).
- Sinais de rompimento de máxima/mínima das últimas 20 velas M1 completas. Stop e alvo são calculados por ATR; parâmetros iniciais configuráveis por ambiente.
- Ticks com atraso superior a `B3_MAX_TICK_AGE_MS` (padrão 2.000 ms), relógio mais de 500 ms adiantado ou fora de ordem são rejeitados. Desvios pequenos do relógio são reportados separadamente em `clock_skew_ms`; eles não são apresentados como latência negativa.
- Preços e volumes não finitos (`NaN`/`Infinity`) são rejeitados.

## Configuração

Defina no serviço de API:

- `B3_INGEST_KEY`: segredo forte compartilhado com o adaptador de feed.
- `B3_MAX_TICK_AGE_MS`: idade máxima aceita, em milissegundos (padrão 2000).
- `B3_STOP_ATR`: multiplicador do ATR para o stop (padrão 1.2).
- `B3_TARGET_ATR`: multiplicador do ATR para o alvo (padrão 2.0).

O adaptador autorizado deve enviar `POST /api/b3/tick` com o cabeçalho `X-B3-Ingest-Key` e JSON:

```json
{
  "symbol": "WINF27",
  "price": 128450,
  "volume": 1,
  "exchange_ts_ms": 1796756400123,
  "source": "nome-do-feed"
}
```

Use o timestamp de evento fornecido pelo próprio feed em milissegundos Unix, não o horário em que o adaptador recebeu a mensagem. O adaptador deve preservar a ordem dos eventos.

## Limites importantes

- **Ainda não há fornecedor de cotações conectado.** Sem um adaptador ligado a um feed B3 autorizado, o status informa que não há dados; o sistema não fabrica preços nem chama dados simulados de tempo real.
- O módulo não inclui UMDF/SBE, conexão direta à B3, credenciais de market data ou licença. A integração depende do fornecedor contratado e das permissões de uso.
- A estratégia de rompimento é uma primeira implementação técnica, não uma estratégia validada nem recomendação de investimento. Os parâmetros precisam ser testados em histórico e em ambiente paper.
- O feed latency apresentado é a diferença entre o horário de evento informado pelo fornecedor e o horário de recebimento no servidor. Sincronização de relógio (NTP/PTP) é essencial para que essa métrica seja confiável.
- Sinais são informativos. Nenhuma ordem é enviada e nenhuma corretora é acionada pelo módulo B3.
