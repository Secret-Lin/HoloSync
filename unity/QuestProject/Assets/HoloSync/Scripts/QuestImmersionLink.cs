using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

/// <summary>Single-session observation socket. No dependency on any task transport.</summary>
public sealed class QuestImmersionLink : IDisposable
{
    private readonly ClientWebSocket client = new ClientWebSocket();
    private readonly CancellationTokenSource lifetime = new CancellationTokenSource();
    private readonly SemaphoreSlim gate = new SemaphoreSlim(1,1);
    private readonly ConcurrentQueue<string> incoming = new ConcurrentQueue<string>();
    private readonly int maxBytes;
    public QuestImmersionLink(int maxBytes = 65536)
    {
        if (maxBytes<1 || maxBytes>8*1024*1024) throw new ArgumentOutOfRangeException(nameof(maxBytes));
        this.maxBytes=maxBytes;
    }
    private volatile bool lost;
    public bool Lost => lost;
    public bool Take(out string json) => incoming.TryDequeue(out json);

    public async Task Open(Uri uri, string hello)
    {
        try
        {
            var token=lifetime.Token;
            using (var timeout=CancellationTokenSource.CreateLinkedTokenSource(token))
            {
                timeout.CancelAfter(8000);
                await client.ConnectAsync(uri,timeout.Token).ConfigureAwait(false);
            }
            await Send(hello).ConfigureAwait(false);
            var buffer=new byte[maxBytes];
            while (!token.IsCancellationRequested)
            {
                int count=0;
                WebSocketReceiveResult received;
                do
                {
                    if (count==buffer.Length) throw new InvalidDataException();
                    received=await client.ReceiveAsync(new ArraySegment<byte>(buffer,count,buffer.Length-count),token).ConfigureAwait(false);
                    if (received.MessageType!=WebSocketMessageType.Text) throw new InvalidDataException();
                    count+=received.Count;
                } while (!received.EndOfMessage);
                if (incoming.Count>=4) throw new InvalidDataException();
                incoming.Enqueue(Encoding.UTF8.GetString(buffer,0,count));
            }
        }
        catch (Exception) { lost=true; }
    }

    public async Task Send(string json)
    {
        try
        {
            var bytes=Encoding.UTF8.GetBytes(json);
            var token=lifetime.Token;
            await gate.WaitAsync(token).ConfigureAwait(false);
            try
            {
                using var timeout=CancellationTokenSource.CreateLinkedTokenSource(token);
                timeout.CancelAfter(4000);
                await client.SendAsync(new ArraySegment<byte>(bytes),WebSocketMessageType.Text,true,timeout.Token).ConfigureAwait(false);
            }
            finally { gate.Release(); }
        }
        catch (Exception) { lost=true; }
    }

    public void Dispose()
    {
        lost=true;
        lifetime.Cancel();
        client.Abort();
        client.Dispose();
        lifetime.Dispose();
    }
}
