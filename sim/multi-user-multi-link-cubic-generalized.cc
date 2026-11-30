/*
 * multi-user-multi-link-cubic-generalized.cc
 *
 * N users x M links generalization (1 <= N, M <= 10) of
 * multi-link-multi-user-cubic.cc. Topology, routing, traffic, TCP CUBIC
 * configuration, timing and every metric definition are carried over
 * unchanged from the 2x2 file; only the per-user / per-link state has been
 * turned into arrays.
 *
 * Topology (M links in series, N users sharing ALL of them):
 *
 *   sender_1 --(access)--\                                              /--(access)-- receiver_1
 *   ...                    R_1 --(LINK 1)-- R_2 -- ... --(LINK M)-- R_{M+1}             ...
 *   sender_N --(access)--/                                              \--(access)-- receiver_N
 *
 * - Access links: 1000 Mbps, 0.1 ms (unchanged).
 * - Link i: cap_i Mbps, delay_i ms, DropTail queue of buffer_i packets.
 * - Loss is organic by default; optional artificial loss per link via
 *   --loss<i> (same once-per-second coin-flip mechanism as the 2x2 file).
 * - Bottleneck capacity = min(cap_1..cap_M).
 * - All flows use the same (beta, C).
 * - Jain's index over the N per-user throughputs (diagnostic, not in utility).
 *
 * Node numbering: senders are nodes 0..N-1 so the per-socket trace paths
 * /NodeList/<i>/$ns3::TcpL4Protocol/SocketList/0/... address user i, exactly
 * like the 2x2 file (nodes 0 and 1).
 *
 * Output: one CSV line on stdout, in the column order of
 * generate_multi_user_multi_link_dataset.py's CSV_HEADER:
 *   tag,nUsers,nLinks,
 *   cap1,delay1,buffer1,loss1, ... ,cap10,delay10,buffer10,loss10,   (unused links = 0)
 *   beta,cubic_c,aggregate_throughput_mbps,per_user_throughput_mbps(';'-joined),
 *   jains_fairness_index,rtt_mean_ms,rtt_min_ms,loss_events_per_sec,
 *   loss_packet_ratio,bottleneck_capacity_mbps,jitter_mean_ms,availability,
 *   retransmission_rate,per_link_loss_events(';'-joined, one per used link)
 *
 * The number of link column groups printed is MAX_LINKS_OUT (default 10). Pass
 * --maxLinksOut=5 to reproduce the old 5x5 column layout exactly.
 *
 * Usage (from the ns-3 root, after copying this file into scratch/):
 *   ./ns3 run "scratch/multi-user-multi-link-cubic-generalized --nUsers=3 --nLinks=2 \
 *        --cap1=50 --delay1=5 --buffer1=200 --cap2=100 --delay2=5 --buffer2=300 \
 *        --beta=0.7 --cubicC=0.4"
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/tcp-cubic.h"
#include "ns3/tcp-socket-base.h"
#include "ns3/tcp-header.h"
#include "ns3/sequence-number.h"

#include <vector>
#include <numeric>
#include <algorithm>
#include <set>
#include <sstream>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE ("MultiUserMultiLinkCubicGeneralized");

static const uint32_t MAX_USERS = 10;
static const uint32_t MAX_LINKS = 10;

// ---- RTT sampling from ALL senders' TCP sockets (combined) ----
static std::vector<double> g_rttSamplesMs;

static void
RttTracer (Time oldRtt, Time newRtt)
{
  if (newRtt.IsPositive ())
    {
      g_rttSamplesMs.push_back (newRtt.GetSeconds () * 1000.0);
    }
}

// ---- Availability: fraction of post-warmup time NOT in CA_LOSS/CA_RECOVERY ----
struct CongStateTracker
{
  TcpSocketState::TcpCongState_t currentState = TcpSocketState::CA_OPEN;
  double lastChangeTime = 0.0;
  double stallTimeAccum = 0.0; // seconds, post-warmup only
};

static CongStateTracker g_congState[MAX_USERS];
static double g_warmupForStall = 0.0;

static bool
IsStallState (TcpSocketState::TcpCongState_t s)
{
  return (s == TcpSocketState::CA_LOSS || s == TcpSocketState::CA_RECOVERY);
}

static void
CongStateChanged (CongStateTracker *tracker, TcpSocketState::TcpCongState_t /*oldState*/,
                  TcpSocketState::TcpCongState_t newState)
{
  double now = Simulator::Now ().GetSeconds ();
  double from = std::max (tracker->lastChangeTime, g_warmupForStall);
  double to = std::max (now, g_warmupForStall);
  if (IsStallState (tracker->currentState) && to > from)
    {
      tracker->stallTimeAccum += (to - from);
    }
  tracker->currentState = newState;
  tracker->lastChangeTime = now;
}

static void
CongStateTracer (uint32_t user, TcpSocketState::TcpCongState_t oldState,
                 TcpSocketState::TcpCongState_t newState)
{
  CongStateChanged (&g_congState[user], oldState, newState);
}

static void
FinalizeStallTime (CongStateTracker *tracker)
{
  double now = Simulator::Now ().GetSeconds ();
  double from = std::max (tracker->lastChangeTime, g_warmupForStall);
  double to = std::max (now, g_warmupForStall);
  if (IsStallState (tracker->currentState) && to > from)
    {
      tracker->stallTimeAccum += (to - from);
    }
  tracker->lastChangeTime = now;
}

// ---- Retransmission rate: retransmitted / total data segments, post-warmup ----
struct RetransTracker
{
  SequenceNumber32 highestSeqSent{0};
  bool initialized = false;
  uint64_t totalSegmentsSent = 0;
  uint64_t retransmittedSegments = 0;
};

static RetransTracker g_retrans[MAX_USERS];

static void
TxTrace (RetransTracker *tracker, Ptr<const Packet> packet, const TcpHeader &header,
         Ptr<const TcpSocketBase> /*socket*/)
{
  uint32_t segLen = packet->GetSize ();
  if (segLen == 0)
    {
      return; // pure ACK
    }
  SequenceNumber32 seq = header.GetSequenceNumber ();
  bool isRetransmission = tracker->initialized && (seq < tracker->highestSeqSent);
  bool postWarmup = Simulator::Now ().GetSeconds () >= g_warmupForStall;
  if (postWarmup)
    {
      tracker->totalSegmentsSent++;
      if (isRetransmission)
        {
          tracker->retransmittedSegments++;
        }
    }
  SequenceNumber32 endSeq = seq + SequenceNumber32 (segLen);
  if (!tracker->initialized || endSeq > tracker->highestSeqSent)
    {
      tracker->highestSeqSent = endSeq;
    }
  tracker->initialized = true;
}

static void
TxTracer (uint32_t user, Ptr<const Packet> packet, const TcpHeader &header,
          Ptr<const TcpSocketBase> socket)
{
  TxTrace (&g_retrans[user], packet, header, socket);
}

static void
ConnectTraces (uint32_t nUsers)
{
  // sender i = NodeList index i (senders are created first)
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      std::string base = "/NodeList/" + std::to_string (i) + "/$ns3::TcpL4Protocol/SocketList/0/";
      Config::ConnectWithoutContextFailSafe (base + "RTT", MakeCallback (&RttTracer));
      Config::ConnectWithoutContextFailSafe (base + "CongState",
                                             MakeBoundCallback (&CongStateTracer, i));
      Config::ConnectWithoutContextFailSafe (base + "Tx", MakeBoundCallback (&TxTracer, i));
    }
}

static void
Heartbeat (double simTime)
{
  std::cerr << "[heartbeat] simulated time = " << Simulator::Now ().GetSeconds () << "s / "
            << simTime << "s (rtt samples so far: " << g_rttSamplesMs.size () << ")" << std::endl;
  if (Simulator::Now ().GetSeconds () + 1.0 < simTime)
    {
      Simulator::Schedule (Seconds (1.0), &Heartbeat, simTime);
    }
}

// ---- Per-user throughput, excluding warm-up ----
static uint64_t g_rxBytesAtWarmup[MAX_USERS] = {0};
static Ptr<PacketSink> g_sink[MAX_USERS];
static uint32_t g_nUsers = 0;

static void
SnapshotWarmupBytes ()
{
  for (uint32_t i = 0; i < g_nUsers; ++i)
    {
      if (g_sink[i])
        {
          g_rxBytesAtWarmup[i] = g_sink[i]->GetTotalRx ();
        }
    }
}

// ---- Optional artificial loss, PER LINK (default 0 = organic only) ----
struct LinkLossState
{
  Ptr<RateErrorModel> errorModel;
  Ptr<UniformRandomVariable> rv;
  uint32_t eventsPostWarmup = 0;
};

static LinkLossState g_linkLoss[MAX_LINKS];
static double g_warmup = 0.0;

static void
OnPhyRxDrop (uint32_t link, Ptr<const Packet> /*p*/)
{
  LinkLossState *state = &g_linkLoss[link];
  if (state->errorModel && state->errorModel->IsEnabled ())
    {
      state->errorModel->Disable ();
      if (Simulator::Now ().GetSeconds () >= g_warmup)
        {
          state->eventsPostWarmup++;
        }
    }
}

static void
LossTick (LinkLossState *state, double lossProb, double simTime)
{
  if (state->rv->GetValue (0.0, 1.0) < lossProb && state->errorModel)
    {
      state->errorModel->Enable ();
    }
  if (Simulator::Now ().GetSeconds () + 1.0 < simTime)
    {
      Simulator::Schedule (Seconds (1.0), &LossTick, state, lossProb, simTime);
    }
}

int
main (int argc, char *argv[])
{
  uint32_t nUsers = 2, nLinks = 2;
  uint32_t maxLinksOut = MAX_LINKS;

  // Per-link parameters; defaults for links 1 and 2 match the 2x2 file.
  double capMbps[MAX_LINKS], delayMs[MAX_LINKS], lossProb[MAX_LINKS];
  uint32_t bufferPkts[MAX_LINKS];
  for (uint32_t i = 0; i < MAX_LINKS; ++i)
    {
      capMbps[i] = 100.0;
      delayMs[i] = 15.0;
      bufferPkts[i] = 300;
      lossProb[i] = 0.0;
    }
  capMbps[0] = 50.0;
  delayMs[0] = 10.0;
  bufferPkts[0] = 200;

  double beta = 0.7, cubicC = 0.4;
  double simTime = 60.0, warmup = 5.0;
  uint32_t mtuBytes = 1500;
  std::string outTag = "";
  double startJitter = 0.0;  // 0 = synchronized start at 0.1 s (old behaviour)
  uint32_t runSeed = 1;      // ns-3 RNG run number; drives the start offsets

  CommandLine cmd;
  cmd.AddValue ("nUsers", "Number of users/flows (1-10)", nUsers);
  cmd.AddValue ("nLinks", "Number of links in series (1-10)", nLinks);
  for (uint32_t i = 0; i < MAX_LINKS; ++i)
    {
      std::string k = std::to_string (i + 1);
      cmd.AddValue ("cap" + k, "Link " + k + " capacity in Mbps", capMbps[i]);
      cmd.AddValue ("delay" + k, "Link " + k + " one-way delay in ms", delayMs[i]);
      cmd.AddValue ("buffer" + k, "Link " + k + " buffer size in packets", bufferPkts[i]);
      cmd.AddValue ("loss" + k, "Link " + k + " OPTIONAL artificial loss prob (0 = organic only)",
                    lossProb[i]);
    }
  cmd.AddValue ("beta", "TCP CUBIC beta (applied to ALL flows)", beta);
  cmd.AddValue ("cubicC", "TCP CUBIC C (applied to ALL flows)", cubicC);
  cmd.AddValue ("simTime", "Total simulation time (s)", simTime);
  cmd.AddValue ("warmup", "Warm-up time excluded from stats (s)", warmup);
  cmd.AddValue ("tag", "Optional passthrough label", outTag);
  cmd.AddValue ("maxLinksOut", "Number of link column groups to print (5 = old 5x5 layout)",
                maxLinksOut);
  cmd.AddValue ("startJitter",
                "Each flow starts at 0.1 s + U(0, startJitter) s (0 = all flows start together)",
                startJitter);
  cmd.AddValue ("runSeed", "ns-3 RNG run number used for the start offsets", runSeed);
  cmd.Parse (argc, argv);

  // Must be set before any random variable is created.
  RngSeedManager::SetSeed (1);
  RngSeedManager::SetRun (runSeed);

  if (startJitter < 0.0 || 0.1 + startJitter + 0.1 >= warmup)
    {
      std::cerr << "[error] startJitter must be >= 0 and leave flows started before warmup ("
                << warmup << " s)" << std::endl;
      return 1;
    }

  if (nUsers < 1 || nUsers > MAX_USERS || nLinks < 1 || nLinks > MAX_LINKS)
    {
      std::cerr << "[error] nUsers and nLinks must be in [1," << MAX_USERS << "] (got nUsers="
                << nUsers << " nLinks=" << nLinks << ")" << std::endl;
      return 1;
    }
  if (maxLinksOut < nLinks || maxLinksOut > MAX_LINKS)
    {
      std::cerr << "[error] maxLinksOut must be in [nLinks," << MAX_LINKS << "]" << std::endl;
      return 1;
    }

  g_nUsers = nUsers;
  g_warmup = warmup;
  g_warmupForStall = warmup;

  Config::SetDefault ("ns3::TcpL4Protocol::SocketType", TypeIdValue (TcpCubic::GetTypeId ()));
  Config::SetDefault ("ns3::TcpCubic::Beta", DoubleValue (beta));
  Config::SetDefault ("ns3::TcpCubic::C", DoubleValue (cubicC));
  Config::SetDefault ("ns3::TcpSocket::SegmentSize", UintegerValue (mtuBytes - 52));
  Config::SetDefault ("ns3::TcpSocket::SndBufSize", UintegerValue (1 << 22));
  Config::SetDefault ("ns3::TcpSocket::RcvBufSize", UintegerValue (1 << 22));

  // -------- Nodes: senders first (0..N-1), then routers, then receivers --------
  NodeContainer senders, routers, receivers;
  senders.Create (nUsers);
  routers.Create (nLinks + 1);
  receivers.Create (nUsers);

  InternetStackHelper internet;
  internet.Install (senders);
  internet.Install (routers);
  internet.Install (receivers);

  PointToPointHelper access;
  access.SetDeviceAttribute ("DataRate", StringValue ("1000Mbps"));
  access.SetChannelAttribute ("Delay", StringValue ("0.1ms"));

  Ptr<Node> rFirst = routers.Get (0);
  Ptr<Node> rLast = routers.Get (nLinks);

  std::vector<NetDeviceContainer> devSenderR (nUsers), devRReceiver (nUsers), devLink (nLinks);
  // Same install order as the 2x2 file: all sender access links, then all receiver access links.
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      devSenderR[i] = access.Install (senders.Get (i), rFirst);
    }
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      devRReceiver[i] = access.Install (rLast, receivers.Get (i));
    }

  // -------- Links 1..M: R_i -> R_{i+1}, SHARED by all flows --------
  for (uint32_t l = 0; l < nLinks; ++l)
    {
      PointToPointHelper link;
      link.SetDeviceAttribute ("DataRate", StringValue (std::to_string (capMbps[l]) + "Mbps"));
      link.SetChannelAttribute ("Delay", StringValue (std::to_string (delayMs[l]) + "ms"));
      link.SetQueue ("ns3::DropTailQueue<Packet>", "MaxSize",
                     QueueSizeValue (QueueSize (QueueSizeUnit::PACKETS, bufferPkts[l])));
      devLink[l] = link.Install (routers.Get (l), routers.Get (l + 1));
    }

  // -------- Optional artificial loss (default off on all links) --------
  for (uint32_t l = 0; l < nLinks; ++l)
    {
      if (lossProb[l] > 0.0)
        {
          g_linkLoss[l].errorModel = CreateObject<RateErrorModel> ();
          g_linkLoss[l].errorModel->SetAttribute ("ErrorRate", DoubleValue (1.0));
          g_linkLoss[l].errorModel->SetAttribute ("ErrorUnit", StringValue ("ERROR_UNIT_PACKET"));
          g_linkLoss[l].errorModel->Disable ();
          devLink[l].Get (1)->SetAttribute ("ReceiveErrorModel",
                                            PointerValue (g_linkLoss[l].errorModel));
          devLink[l].Get (1)->TraceConnectWithoutContext ("PhyRxDrop",
                                                          MakeBoundCallback (&OnPhyRxDrop, l));
          g_linkLoss[l].rv = CreateObject<UniformRandomVariable> ();
          Simulator::Schedule (Seconds (1.0), &LossTick, &g_linkLoss[l], lossProb[l], simTime);
        }
    }

  // -------- IP addressing: one /24 per point-to-point segment --------
  // 10.1.x.0 for sender access, 10.2.x.0 for links, 10.3.x.0 for receiver access
  Ipv4AddressHelper ipv4;
  std::vector<Ipv4InterfaceContainer> ifRReceiver (nUsers);
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      ipv4.SetBase (("10.1." + std::to_string (i + 1) + ".0").c_str (), "255.255.255.0");
      ipv4.Assign (devSenderR[i]);
    }
  for (uint32_t l = 0; l < nLinks; ++l)
    {
      ipv4.SetBase (("10.2." + std::to_string (l + 1) + ".0").c_str (), "255.255.255.0");
      ipv4.Assign (devLink[l]);
    }
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      ipv4.SetBase (("10.3." + std::to_string (i + 1) + ".0").c_str (), "255.255.255.0");
      ifRReceiver[i] = ipv4.Assign (devRReceiver[i]);
    }

  Ipv4GlobalRoutingHelper::PopulateRoutingTables ();

  // -------- Applications: N independent bulk TCP flows sharing all links --------
  const uint16_t basePort = 50000;
  std::set<uint16_t> ports;
  Ptr<UniformRandomVariable> startRv = CreateObject<UniformRandomVariable> ();
  double lastStart = 0.1;
  std::ostringstream startLog;
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      uint16_t port = basePort + i;
      ports.insert (port);

      PacketSinkHelper sinkHelper ("ns3::TcpSocketFactory",
                                   InetSocketAddress (Ipv4Address::GetAny (), port));
      ApplicationContainer sinkApp = sinkHelper.Install (receivers.Get (i));
      sinkApp.Start (Seconds (0.0));
      sinkApp.Stop (Seconds (simTime));
      g_sink[i] = DynamicCast<PacketSink> (sinkApp.Get (0));

      BulkSendHelper sourceHelper ("ns3::TcpSocketFactory",
                                   InetSocketAddress (ifRReceiver[i].GetAddress (1), port));
      sourceHelper.SetAttribute ("MaxBytes", UintegerValue (0));
      ApplicationContainer sourceApp = sourceHelper.Install (senders.Get (i));
      double t0 = 0.1 + (startJitter > 0.0 ? startRv->GetValue (0.0, startJitter) : 0.0);
      lastStart = std::max (lastStart, t0);
      startLog << (i ? ";" : "") << t0;
      sourceApp.Start (Seconds (t0));
      sourceApp.Stop (Seconds (simTime));
    }
  std::cerr << "[start] runSeed=" << runSeed << " startJitter=" << startJitter
            << " flowStarts=" << startLog.str () << std::endl;

  Simulator::Schedule (Seconds (warmup), &SnapshotWarmupBytes);
  // Sockets exist only once each BulkSend app has started, so connect after the last start.
  Simulator::Schedule (Seconds (lastStart + 0.1), &ConnectTraces, nUsers);
  Simulator::Schedule (Seconds (1.0), &Heartbeat, simTime);

  FlowMonitorHelper flowmonHelper;
  Ptr<FlowMonitor> monitor = flowmonHelper.InstallAll ();

  Simulator::Stop (Seconds (simTime));
  Simulator::Run ();

  for (uint32_t i = 0; i < nUsers; ++i)
    {
      FinalizeStallTime (&g_congState[i]);
    }

  monitor->CheckForLostPackets ();
  Ptr<Ipv4FlowClassifier> classifier =
      DynamicCast<Ipv4FlowClassifier> (flowmonHelper.GetClassifier ());
  std::map<FlowId, FlowMonitor::FlowStats> stats = monitor->GetFlowStats ();

  double txPackets = 0.0, lostPackets = 0.0;
  double effectiveDuration = simTime - warmup;
  double jitterSumSeconds = 0.0;
  uint64_t jitterPacketCount = 0;

  for (auto const &kv : stats)
    {
      Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow (kv.first);
      if (ports.find (t.destinationPort) == ports.end ())
        {
          continue; // reverse (ACK) flows
        }
      txPackets += kv.second.txPackets;
      lostPackets += kv.second.lostPackets;
      jitterSumSeconds += kv.second.jitterSum.GetSeconds ();
      if (kv.second.rxPackets > 1)
        {
          jitterPacketCount += (kv.second.rxPackets - 1);
        }
    }

  std::vector<double> throughputMbps (nUsers, 0.0);
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      uint64_t totalRx = g_sink[i] ? g_sink[i]->GetTotalRx () : 0;
      uint64_t postRx = (totalRx > g_rxBytesAtWarmup[i]) ? (totalRx - g_rxBytesAtWarmup[i]) : 0;
      throughputMbps[i] = (postRx * 8.0) / (effectiveDuration * 1e6);
    }
  double aggregateThroughputMbps = std::accumulate (throughputMbps.begin (), throughputMbps.end (), 0.0);

  double sumXSquared = 0.0;
  for (double x : throughputMbps)
    {
      sumXSquared += x * x;
    }
  double jainsFairnessIndex =
      (sumXSquared > 0) ? (aggregateThroughputMbps * aggregateThroughputMbps) / (nUsers * sumXSquared)
                        : 1.0;

  uint32_t totalArtificialLossEvents = 0;
  bool anyArtificialLoss = false;
  for (uint32_t l = 0; l < nLinks; ++l)
    {
      totalArtificialLossEvents += g_linkLoss[l].eventsPostWarmup;
      anyArtificialLoss = anyArtificialLoss || (lossProb[l] > 0.0);
    }
  double lossEventsPerSec;
  if (anyArtificialLoss)
    {
      lossEventsPerSec = (effectiveDuration > 0) ? (totalArtificialLossEvents / effectiveDuration) : 0.0;
    }
  else
    {
      lossEventsPerSec = (effectiveDuration > 0) ? (lostPackets / effectiveDuration) : 0.0;
    }
  double lossPacketRatio = (txPackets > 0) ? (lostPackets / txPackets) : 0.0;

  double rttMeanMs = 0.0, rttMinMs = 0.0;
  if (!g_rttSamplesMs.empty ())
    {
      size_t skip = static_cast<size_t> (g_rttSamplesMs.size () * (warmup / simTime));
      std::vector<double> post (g_rttSamplesMs.begin () + std::min (skip, g_rttSamplesMs.size ()),
                                g_rttSamplesMs.end ());
      if (post.empty ())
        {
          post = g_rttSamplesMs;
        }
      rttMeanMs = std::accumulate (post.begin (), post.end (), 0.0) / post.size ();
      rttMinMs = *std::min_element (post.begin (), post.end ());
    }
  else
    {
      double sumDelay = 0.0;
      for (uint32_t l = 0; l < nLinks; ++l)
        {
          sumDelay += delayMs[l];
        }
      rttMeanMs = 2 * sumDelay;
      rttMinMs = rttMeanMs;
    }

  double bottleneckCapacityMbps = *std::min_element (capMbps, capMbps + nLinks);

  double jitterMeanMs = (jitterPacketCount > 0)
                            ? (jitterSumSeconds / static_cast<double> (jitterPacketCount)) * 1000.0
                            : 0.0;

  double stallSum = 0.0;
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      stallSum += g_congState[i].stallTimeAccum;
    }
  double avgStallFraction = (effectiveDuration > 0) ? (stallSum / (nUsers * effectiveDuration)) : 0.0;
  double availability = std::max (0.0, std::min (1.0, 1.0 - avgStallFraction));

  uint64_t totalSegmentsSent = 0, totalRetransmitted = 0;
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      totalSegmentsSent += g_retrans[i].totalSegmentsSent;
      totalRetransmitted += g_retrans[i].retransmittedSegments;
    }
  double retransmissionRate =
      (totalSegmentsSent > 0) ? static_cast<double> (totalRetransmitted) / totalSegmentsSent : 0.0;

  Simulator::Destroy ();

  std::ostringstream perUser, perLink;
  for (uint32_t i = 0; i < nUsers; ++i)
    {
      perUser << (i ? ";" : "") << throughputMbps[i];
    }
  for (uint32_t l = 0; l < nLinks; ++l)
    {
      perLink << (l ? ";" : "") << g_linkLoss[l].eventsPostWarmup;
    }

  std::cerr << "[debug] nUsers=" << nUsers << " nLinks=" << nLinks << " perUser=" << perUser.str ()
            << " jains=" << jainsFairnessIndex << " lostPackets=" << lostPackets
            << " perLinkLossEvents=" << perLink.str () << " jitterMeanMs=" << jitterMeanMs
            << " availability=" << availability << " retransmissionRate=" << retransmissionRate
            << " (retrans " << totalRetransmitted << "/" << totalSegmentsSent << ")" << std::endl;

  std::cout << (outTag.empty () ? "" : outTag + ",") << nUsers << "," << nLinks;
  for (uint32_t l = 0; l < maxLinksOut; ++l)
    {
      if (l < nLinks)
        {
          std::cout << "," << capMbps[l] << "," << delayMs[l] << "," << bufferPkts[l] << ","
                    << lossProb[l];
        }
      else
        {
          std::cout << ",0,0,0,0";
        }
    }
  std::cout << "," << beta << "," << cubicC << "," << aggregateThroughputMbps << ","
            << perUser.str () << "," << jainsFairnessIndex << "," << rttMeanMs << "," << rttMinMs
            << "," << lossEventsPerSec << "," << lossPacketRatio << "," << bottleneckCapacityMbps
            << "," << jitterMeanMs << "," << availability << "," << retransmissionRate << ","
            << perLink.str () << std::endl;

  return 0;
}
