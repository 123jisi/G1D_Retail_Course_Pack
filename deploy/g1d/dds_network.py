"""G1-D network adaptation: multicast discovery, unicast application data."""
def configure_unicast_data():
    import unitree_sdk2py.core.channel as channel
    if channel.ChannelFactory._ChannelFactory__initialized:
        raise RuntimeError('configure G1-D DDS transport before initialization')
    xml=channel.ChannelConfigHasInterface
    if '<AllowMulticast>' in xml:
        raise RuntimeError('unexpected existing DDS multicast override')
    if xml.count('<General>')!=1:raise RuntimeError('unexpected Unitree DDS XML layout')
    # Process-local configuration only; installed SDK and robot services stay
    # unchanged. SPDP discovery uses multicast; command/state data uses unicast.
    channel.ChannelConfigHasInterface=xml.replace('<General>',
        '<General><AllowMulticast>spdp</AllowMulticast>')
    return 'multicast_discovery_unicast_data'
